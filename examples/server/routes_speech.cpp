#include "routes.h"

#include <filesystem>
#include <fstream>

#include "async_jobs.h"
#include "common/speech.h"
#include "library.h"
#include "model_catalog.h"

namespace fs = std::filesystem;

// IndicF5 checkpoints under <models>/speech_models/: a .safetensors file with vocab.txt beside it
// (or in a checkpoints/ folder, as in the ai4bharat/IndicF5 repository).
static json find_speech_models(const ServerRuntime& runtime) {
    json models = json::array();
    for (const auto& root : get_model_roots(*runtime.svr_params)) {
        for (const auto& directory : model_category_directories(root, "speech_models")) {
            std::error_code error;
            for (fs::recursive_directory_iterator it(directory, fs::directory_options::skip_permission_denied, error), end;
                 !error && it != end; it.increment(error)) {
                if (it.depth() > 3 || !it->is_regular_file() || it->path().extension() != ".safetensors")
                    continue;
                const auto dir = it->path().parent_path();
                if (!fs::exists(dir / "vocab.txt") && !fs::exists(dir / "checkpoints" / "vocab.txt"))
                    continue;
                std::error_code relative_error;
                models.push_back({{"path", it->path().u8string()},
                                  {"name", fs::relative(it->path(), directory, relative_error).generic_u8string()},
                                  {"root", root.label}});
            }
        }
    }
    return models;
}

static bool write_bytes(const fs::path& path, const std::string& bytes) {
    std::error_code error;
    fs::create_directories(path.parent_path(), error);
    std::ofstream file(path, std::ios::binary);
    return static_cast<bool>(file.write(bytes.data(), std::streamsize(bytes.size())));
}

void register_speech_endpoints(httplib::Server& svr, ServerRuntime& rt) {
    ServerRuntime* runtime = &rt;
    RuntimeRoutes routes(svr, rt);

    routes.get("/sdcpp/v1/speech/models", [runtime](const httplib::Request&, httplib::Response& res) {
        res.set_content(json({{"models", find_speech_models(*runtime)}}).dump(), "application/json");
    });

    routes.post("/sdcpp/v1/speech", [runtime](const httplib::Request& req, httplib::Response& res) {
        auto fail = [&](int status, const std::string& message) {
            res.status = status;
            res.set_content(json({{"error", message}}).dump(), "application/json");
        };
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception&) {
            return fail(400, "speech request must be JSON");
        }
        if (!body.is_object())
            return fail(400, "speech request must be an object");
        SpeechRequest request;
        try {
            request.text        = body.at("text").get<std::string>();
            request.ref_text    = body.at("ref_text").get<std::string>();
            request.steps       = body.value("steps", 32);
            request.cfg         = body.value("cfg", 2.f);
            request.speed       = body.value("speed", 1.f);
            request.seed        = body.value("seed", int64_t(0));
            request.postprocess = body.value("postprocess", true);
        } catch (const std::exception&) {
            return fail(400, "speech needs text and ref_text strings; steps, cfg, speed and seed are numbers");
        }
        if (request.seed < 0)
            request.seed = unix_timestamp_now_ms() % 2147483647;
        if (request.text.empty() || request.ref_text.empty())
            return fail(400, "text and ref_text must not be empty");
        if (request.steps < 1 || request.steps > 256 || !(request.speed >= 0.25f && request.speed <= 4.f) || !(request.cfg >= 0.f && request.cfg <= 20.f))
            return fail(400, "steps must be 1-256, speed 0.25-4 and cfg 0-20");

        const auto models    = find_speech_models(*runtime);
        const auto requested = body.value("model", std::string());
        for (const auto& model : models)
            if (requested.empty() || model.at("path") == requested || model.at("name") == requested) {
                request.model_path = model.at("path").get<std::string>();
                break;
            }
        if (request.model_path.empty())
            return fail(400, models.empty() ? "no speech model installed: put the IndicF5 model.safetensors and vocab.txt in models/speech_models/<folder>/"
                                            : "unknown speech model '" + requested + "'");

        const std::string upload = body.value("ref_audio", std::string());
        std::string audio        = upload;
        if (const auto comma = audio.find(','); audio.rfind("data:", 0) == 0 && comma != std::string::npos)
            audio = audio.substr(comma + 1);
        std::string wav;
        if (audio.empty() || !decode_base64(audio, wav) || wav.rfind("RIFF", 0) != 0)
            return fail(400, "ref_audio must be a base64 (or data URL) WAV clip");

        auto job      = std::make_shared<AsyncGenerationJob>();
        job->kind     = AsyncJobKind::Speech;
        auto& manager = *runtime->async_job_manager;
        {
            std::lock_guard<std::mutex> lock(manager.mutex);
            job->id = make_async_job_id(manager);
        }
        // audio::load reads a file, so the uploaded clip is staged in the temporary folder for the run.
        std::error_code error;
        job->speech_input_path = (fs::temp_directory_path(error) / "sd-server-speech" / (job->id + "-reference.wav")).u8string();
        if (!write_bytes(fs::u8path(job->speech_input_path), wav))
            return fail(500, "cannot stage the reference audio");
        request.ref_audio_path = job->speech_input_path;
        job->dgl_source        = speech_dgl_source(request);

        const auto inputs = save_job_inputs(*runtime, {{"ref_audios", json::array({upload})}});
        job->summary      = {{"kind", "speech"},
                             {"prompt", request.text},
                             {"ref_text", request.ref_text},
                             {"seed", request.seed},
                             {"steps", request.steps},
                             {"cfg", request.cfg},
                             {"speed", request.speed},
                             {"recipe", "IndicF5"},
                             {"models", {{"speech_model", request.model_path}}}};
        if (!inputs.empty())
            job->summary["inputs"] = inputs;

        std::lock_guard<std::mutex> lock(manager.mutex);
        purge_expired_jobs(manager);
        if (count_pending_jobs(manager) >= manager.max_pending_jobs) {
            fs::remove(fs::u8path(job->speech_input_path), error);
            return fail(429, "Job queue is full");
        }
        manager.jobs.emplace(job->id, job);
        manager.queue.push_back(job->id);
        auto response        = make_async_job_json(manager, *job);
        response["poll_url"] = "/sdcpp/v1/jobs/" + job->id;
        res.status           = 202;
        res.set_content(response.dump(), "application/json");
        manager.cv.notify_one();
    });
}
