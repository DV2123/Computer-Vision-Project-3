#pragma once
#include <opencv2/opencv.hpp>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include "features.h"

// ─────────────────────────────────────────────────────────────────────────────
// TASK 5 — Training Data Collection
//
// CSV format (6 feature columns):
//   label, percentFilled, hwRatio, compactness, hu0, hu1, hu2
// ─────────────────────────────────────────────────────────────────────────────

struct TrainingSample
{
    std::string label;
    FeatureVec  features;
};

inline bool saveSample(const std::string& dbPath,
    const std::string& label,
    const FeatureVec& fv)
{
    std::ifstream check(dbPath);
    bool isNew = !check.good();
    check.close();

    std::ofstream file(dbPath, std::ios::app);
    if (!file.is_open())
    {
        std::cerr << "[Training] ERROR: cannot open " << dbPath << "\n";
        return false;
    }

    if (isNew)
        file << "label,percentFilled,hwRatio,compactness,hu0,hu1,hu2\n";

    file << label << ","
        << fv.percentFilled << ","
        << fv.hwRatio << ","
        << fv.compactness << ","
        << fv.hu[0] << ","
        << fv.hu[1] << ","
        << fv.hu[2] << "\n";

    file.close();
    std::cout << "[Training] Saved sample for \"" << label
        << "\" -> " << dbPath << "\n";
    return true;
}

inline std::vector<TrainingSample> loadDatabase(const std::string& dbPath)
{
    std::vector<TrainingSample> db;
    std::ifstream file(dbPath);

    if (!file.is_open())
    {
        std::cout << "[Training] No database found at " << dbPath << "\n";
        return db;
    }

    std::string line;
    bool firstLine = true;

    while (std::getline(file, line))
    {
        if (firstLine) { firstLine = false; continue; }
        if (line.empty()) continue;

        std::istringstream       ss(line);
        std::string              token;
        std::vector<std::string> tokens;

        while (std::getline(ss, token, ','))
            tokens.push_back(token);

        // Now expects 7 tokens: label + 6 features
        if (tokens.size() < 7) continue;

        TrainingSample s;
        s.label = tokens[0];

        try
        {
            s.features.percentFilled = std::stod(tokens[1]);
            s.features.hwRatio = std::stod(tokens[2]);
            s.features.compactness = std::stod(tokens[3]);
            s.features.hu[0] = std::stod(tokens[4]);
            s.features.hu[1] = std::stod(tokens[5]);
            s.features.hu[2] = std::stod(tokens[6]);
            db.push_back(s);
        }
        catch (...)
        {
            std::cerr << "[Training] Skipping malformed line: " << line << "\n";
        }
    }

    std::cout << "[Training] Loaded " << db.size()
        << " samples from " << dbPath << "\n";
    return db;
}

inline void printDatabase(const std::vector<TrainingSample>& db)
{
    if (db.empty()) { std::cout << "[Training] Database is empty.\n"; return; }

    std::cout << "[Training] Database contents (" << db.size() << " samples):\n"
        << std::left
        << std::setw(18) << "Label"
        << std::setw(14) << "PercentFill"
        << std::setw(10) << "H/W"
        << std::setw(12) << "Compact"
        << std::setw(10) << "hu0"
        << std::setw(10) << "hu1"
        << std::setw(10) << "hu2"
        << "\n" << std::string(84, '-') << "\n";

    for (const auto& s : db)
    {
        std::cout << std::left << std::setw(18) << s.label
            << std::fixed << std::setprecision(4)
            << std::setw(14) << s.features.percentFilled
            << std::setw(10) << s.features.hwRatio
            << std::setw(12) << s.features.compactness
            << std::setw(10) << s.features.hu[0]
            << std::setw(10) << s.features.hu[1]
            << std::setw(10) << s.features.hu[2]
            << "\n";
    }
}

inline bool collectSample(const std::string& dbPath,
    const cv::Mat& labels,
    const std::vector<RegionInfo>& regions)
{
    if (regions.empty())
    {
        std::cout << "[Training] No regions detected.\n"
            "           Check Threshold/Cleaned windows.\n";
        return false;
    }

    const RegionInfo* primary = nullptr;
    for (const auto& r : regions)
    {
        if (r.touchesBorder) continue;
        if (primary == nullptr || r.area > primary->area)
            primary = &r;
    }

    if (primary == nullptr)
    {
        primary = &regions[0];
        std::cout << "[Training] WARNING: region touches border — capturing anyway.\n";
    }

    FeatureVec fv = computeFeatures(labels, *primary);
    printFeatureVec("Current object", fv);

    std::cout << "\n[Training] Enter label for this object: ";
    std::string label;
    std::getline(std::cin, label);

    label.erase(0, label.find_first_not_of(" \t\r\n"));
    label.erase(label.find_last_not_of(" \t\r\n") + 1);

    if (label.empty())
    {
        std::cout << "[Training] Empty label — discarded.\n";
        return false;
    }

    return saveSample(dbPath, label, fv);
}

inline void drawTrainingBanner(cv::Mat& display, const std::string& status)
{
    cv::Mat bar = display(cv::Rect(0, 0, display.cols, 40));
    bar *= 0.4;
    cv::putText(display,
        "TRAINING MODE  |  N = capture  |  " + status,
        cv::Point(8, 28),
        cv::FONT_HERSHEY_SIMPLEX, 0.6,
        cv::Scalar(0, 230, 255), 2, cv::LINE_AA);
}