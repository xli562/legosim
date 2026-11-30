#pragma once
#include <memory>
#include <string>
#include <vector>

#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG   // must precede the include
#define SPDLOG_LEVEL_NAMES {"TRACE", "DEBUG", "INFO ", "WARN ", "ERROR", "CRIT ", "OFF  "}
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>

// @brief Logs to stderr, and to log_path if non-empty.
// @param name     (string) Logger name, e.g. "asic" or "mem"
// @param log_path (string) Optional log file path
// @note  Call once at the top of main().
inline void initLogging(const std::string& name, const std::string& log_path="") {
    std::vector<spdlog::sink_ptr> sinks;
    sinks.push_back(std::make_shared<spdlog::sinks::stderr_color_sink_mt>());
    if (!log_path.empty())
        sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_path, true));

    auto logger = std::make_shared<spdlog::logger>(name, sinks.begin(), sinks.end());
    logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [%s:%#] %v");
    logger->set_level(spdlog::level::debug);
    spdlog::set_default_logger(logger);
}
