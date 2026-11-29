#include "routes.h"

#include <algorithm>
#include <filesystem>
#include <fstream>

#include "async_jobs.h"
#include "common/speech.h"
#include "library.h"
#include "model_catalog.h"
#include "studio_settings.h"

namespace fs = std::filesystem;

// Speech checkpoints under <models>/speech_models/: IndicF5 is a .safetensors file with vocab.txt
// beside it (or in a checkpoints/ folder, as in the ai4bharat/IndicF5 repository); Indic Parler-TTS
// is a .safetensors file with its tokenizer.json beside it.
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
                const char* family = nullptr;
                if (fs::exists(dir / "vocab.txt") || fs::exists(dir / "checkpoints" / "vocab.txt"))
                    family = "indicf5";
                else if (fs::exists(dir / "tokenizer.json"))
                    family = "parler";
                if (!family)
                    continue;
                std::error_code relative_error;
                models.push_back({{"path", it->path().u8string()},
                                  {"name", fs::relative(it->path(), directory, relative_error).generic_u8string()},
                                  {"family", family},
                                  {"root", root.label}});
            }
        }
    }
    // The first model is the default; keep IndicF5 there so reference voices keep working.
    std::stable_partition(models.begin(), models.end(), [](const json& m) { return m.at("family") == "indicf5"; });
    return models;
}

// Reference voices: the built-in ones in <sd-server folder>/voices/voices.json, then the user's
// WAV clips in <models>/speech_models/voices/ with the transcript in a .txt file of the same name.
static json find_speech_voices(const ServerRuntime& runtime) {
    json voices = json::array();
    std::error_code error;
    const auto builtin = server_executable_folder() / "voices";
    if (std::ifstream file(builtin / "voices.json", std::ios::binary); file) {
        try {
            const json catalog = json::parse(file);
            for (auto voice : catalog.at("voices")) {
                const auto path = builtin / fs::u8path(voice.at("file").get<std::string>());
                if (voice.at("file").get<std::string>().find_first_of("/\\") != std::string::npos || !fs::is_regular_file(path, error))
                    continue;
                voice["path"]    = path.u8string();
                voice["builtin"] = true;
                voices.push_back(std::move(voice));
            }
        } catch (const std::exception&) {
        }
    }
    for (const auto& root : get_model_roots(*runtime.svr_params))
        for (const auto& directory : model_category_directories(root, "speech_models")) {
            const auto folder = directory / "voices";
            if (!fs::is_directory(folder, error))
                continue;
            for (const auto& entry : fs::directory_iterator(folder, error)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".wav")
                    continue;
                std::ifstream text(fs::path(entry.path()).replace_extension(".txt"), std::ios::binary);
                std::string transcript{std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>()};
                while (!transcript.empty() && std::isspace(static_cast<unsigned char>(transcript.back())))
                    transcript.pop_back();
                if (transcript.empty())
                    continue;
                const auto stem = entry.path().stem().u8string();
                voices.push_back({{"id", "user-" + stem}, {"name", stem}, {"file", entry.path().filename().u8string()},
                                  {"transcript", transcript}, {"path", entry.path().u8string()}, {"builtin", false}});
            }
        }
    for (auto& voice : voices)
        voice["url"] = "/sdcpp/v1/speech/voices/" + voice.at("id").get<std::string>() + "/audio";
    return voices;
}

static json public_voices(json voices) {
    for (auto& voice : voices)
        voice.erase("path");
    return voices;
}

static const json* find_voice(const json& voices, const std::string& id) {
    for (const auto& voice : voices)
        if (voice.at("id") == id)
            return &voice;
    return nullptr;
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

    routes.get("/sdcpp/v1/speech/voices", [runtime](const httplib::Request&, httplib::Response& res) {
        res.set_content(json({{"voices", public_voices(find_speech_voices(*runtime))}}).dump(), "application/json");
    });

    routes.get(R"(/sdcpp/v1/speech/voices/([A-Za-z0-9_.\-]+)/audio)", [runtime](const httplib::Request& req, httplib::Response& res) {
        const auto voices = find_speech_voices(*runtime);
        const auto* voice = find_voice(voices, req.matches[1]);
        std::ifstream file(voice ? fs::u8path(voice->at("path").get<std::string>()) : fs::path(), std::ios::binary);
        if (!voice || !file) {
            res.status = 404;
            res.set_content(R"({"error":"voice not found"})", "application/json");
            return;
        }
        res.set_content(std::string{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()}, "audio/wav");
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
            request.ref_text    = body.value("ref_text", std::string());
            request.steps       = body.value("steps", 32);
            request.cfg         = body.value("cfg", 2.f);
            request.speed       = body.value("speed", 1.f);
            request.seed        = body.value("seed", int64_t(0));
            request.postprocess = body.value("postprocess", true);
            request.description = body.value("description", std::string());
            request.temperature = body.value("temperature", 1.f);
        } catch (const std::exception&) {
            return fail(400, "speech needs text, ref_text and description strings; steps, cfg, speed, temperature and seed are numbers");
        }
        if (request.seed < 0)
            request.seed = unix_timestamp_now_ms() % 2147483647;

        const auto models    = find_speech_models(*runtime);
        const auto requested = body.value("model", std::string());
        std::string family;
        for (const auto& model : models)
            if (requested.empty() || model.at("path") == requested || model.at("name") == requested) {
                request.model_path = model.at("path").get<std::string>();
                family             = model.at("family").get<std::string>();
                break;
            }
        if (request.model_path.empty())
            return fail(400, models.empty() ? "no speech model installed: put IndicF5 (model.safetensors, vocab.txt) or Indic Parler-TTS (model.safetensors, tokenizer.json) in models/speech_models/<folder>/"
                                            : "unknown speech model '" + requested + "'");

        if (family == "parler") {
            if (request.text.empty() || request.description.empty())
                return fail(400, "Indic Parler-TTS needs text and a voice description");
            if (!(request.temperature > 0.f && request.temperature <= 5.f))
                return fail(400, "temperature must be in (0, 5]");
            auto job      = std::make_shared<AsyncGenerationJob>();
            job->kind     = AsyncJobKind::Speech;
            auto& manager = *runtime->async_job_manager;
            std::lock_guard<std::mutex> lock(manager.mutex);
            job->id         = make_async_job_id(manager);
            job->dgl_source = speech_dgl_source(request);
            job->summary    = {{"kind", "speech"},
                               {"prompt", request.text},
                               {"description", request.description},
                               {"seed", request.seed},
                               {"temperature", request.temperature},
                               {"recipe", "Indic Parler-TTS"},
                               {"models", {{"speech_model", request.model_path}}}};
            purge_expired_jobs(manager);
            if (count_pending_jobs(manager) >= manager.max_pending_jobs)
                return fail(429, "Job queue is full");
            manager.jobs.emplace(job->id, job);
            manager.queue.push_back(job->id);
            auto response        = make_async_job_json(manager, *job);
            response["poll_url"] = "/sdcpp/v1/jobs/" + job->id;
            res.status           = 202;
            res.set_content(response.dump(), "application/json");
            manager.cv.notify_one();
            return;
        }
        request.description.clear();

        const auto voice_id = body.value("voice", std::string());
        json voice;
        if (!voice_id.empty()) {
            const auto voices = find_speech_voices(*runtime);
            const auto* found = find_voice(voices, voice_id);
            if (!found)
                return fail(400, "unknown voice '" + voice_id + "'");
            voice = *found;
            if (request.ref_text.empty())
                request.ref_text = voice.at("transcript").get<std::string>();
        }
        if (request.text.empty() || request.ref_text.empty())
            return fail(400, "text and ref_text (or a voice) must not be empty");
        if (request.steps < 1 || request.steps > 256 || !(request.speed >= 0.25f && request.speed <= 4.f) || !(request.cfg >= 0.f && request.cfg <= 20.f))
            return fail(400, "steps must be 1-256, speed 0.25-4 and cfg 0-20");

        const std::string upload = voice.is_null() ? body.value("ref_audio", std::string()) : std::string();
        std::string audio        = upload;
        if (const auto comma = audio.find(','); audio.rfind("data:", 0) == 0 && comma != std::string::npos)
            audio = audio.substr(comma + 1);
        std::string wav;
        if (voice.is_null() && (audio.empty() || !decode_base64(audio, wav) || wav.rfind("RIFF", 0) != 0))
            return fail(400, "ref_audio must be a base64 (or data URL) WAV clip, or pick a voice");

        auto job      = std::make_shared<AsyncGenerationJob>();
        job->kind     = AsyncJobKind::Speech;
        auto& manager = *runtime->async_job_manager;
        {
            std::lock_guard<std::mutex> lock(manager.mutex);
            job->id = make_async_job_id(manager);
        }
        // audio::load reads a file, so an uploaded clip is staged in the temporary folder for the run.
        std::error_code error;
        if (voice.is_null()) {
            job->speech_input_path = (fs::temp_directory_path(error) / "sd-server-speech" / (job->id + "-reference.wav")).u8string();
            if (!write_bytes(fs::u8path(job->speech_input_path), wav))
                return fail(500, "cannot stage the reference audio");
            request.ref_audio_path = job->speech_input_path;
        } else {
            request.ref_audio_path = voice.at("path").get<std::string>();
        }
        job->dgl_source = speech_dgl_source(request);

        const auto inputs = voice.is_null() ? save_job_inputs(*runtime, {{"ref_audios", json::array({upload})}}) : json::object();
        job->summary      = {{"kind", "speech"},
                             {"prompt", request.text},
                             {"ref_text", request.ref_text},
                             {"seed", request.seed},
                             {"steps", request.steps},
                             {"cfg", request.cfg},
                             {"speed", request.speed},
                             {"recipe", "IndicF5"},
                             {"voice", voice_id},
                             {"models", {{"speech_model", request.model_path}}}};
        if (!inputs.empty())
            job->summary["inputs"] = inputs;

        std::lock_guard<std::mutex> lock(manager.mutex);
        purge_expired_jobs(manager);
        if (count_pending_jobs(manager) >= manager.max_pending_jobs) {
            if (!job->speech_input_path.empty())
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
