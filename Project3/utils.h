#pragma once
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Draws a label string onto a copy of the image and returns it.
// ─────────────────────────────────────────────────────────────────────────────
inline cv::Mat labelImage(const cv::Mat& img, const std::string& text)
{
    cv::Mat out = img.clone();
    // Dark background bar behind text for readability
    cv::rectangle(out, cv::Point(0, 0),
        cv::Point(out.cols, 32),
        cv::Scalar(20, 20, 20), cv::FILLED);
    cv::putText(out, text, cv::Point(8, 22),
        cv::FONT_HERSHEY_SIMPLEX, 0.7,
        cv::Scalar(0, 220, 0), 2);
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// Save each panel as a SEPARATE image file.
// Files saved:
//   <base>_original.png
//   <base>_threshold.png
//   <base>_cleaned.png
//   <base>_regions.png
//   <base>_classification.png  (only if overlay provided)
// ─────────────────────────────────────────────────────────────────────────────
inline void saveSeparatePanels(const std::string& base,
    const cv::Mat& original,
    const cv::Mat& binary,
    const cv::Mat& cleaned,
    const cv::Mat& regionMap,
    const cv::Mat& classOverlay = cv::Mat())
{
    // Original
    cv::Mat orig = labelImage(original, "Original");
    cv::imwrite(base + "_original.png", orig);
    std::cout << "[Saved] " << base << "_original.png\n";

    // Threshold
    cv::Mat colorBin;
    cv::cvtColor(binary, colorBin, cv::COLOR_GRAY2BGR);
    cv::Mat thresh = labelImage(colorBin, "Threshold");
    cv::imwrite(base + "_threshold.png", thresh);
    std::cout << "[Saved] " << base << "_threshold.png\n";

    // Cleaned
    cv::Mat colorClean;
    cv::cvtColor(cleaned, colorClean, cv::COLOR_GRAY2BGR);
    cv::Mat clean = labelImage(colorClean, "Cleaned");
    cv::imwrite(base + "_cleaned.png", clean);
    std::cout << "[Saved] " << base << "_cleaned.png\n";

    // Region map
    cv::Mat reg = labelImage(regionMap, "Regions");
    cv::imwrite(base + "_regions.png", reg);
    std::cout << "[Saved] " << base << "_regions.png\n";

    // Classification overlay (optional)
    if (!classOverlay.empty())
    {
        cv::Mat cls = labelImage(classOverlay, "Classification");
        cv::imwrite(base + "_classification.png", cls);
        std::cout << "[Saved] " << base << "_classification.png\n";
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Save the classic 4-panel combined image (kept for compatibility).
// ─────────────────────────────────────────────────────────────────────────────
inline void saveReportImage(const cv::Mat& bgr,
    const cv::Mat& binary,
    const std::string& filename,
    const cv::Mat& cleaned = cv::Mat())
{
    cv::Mat colorBinary;
    cv::cvtColor(binary, colorBinary, cv::COLOR_GRAY2BGR);

    std::vector<cv::Mat> panels;
    panels.push_back(labelImage(bgr, "Original"));
    panels.push_back(labelImage(colorBinary, "Threshold"));

    if (!cleaned.empty())
    {
        cv::Mat colorCleaned;
        cv::cvtColor(cleaned, colorCleaned, cv::COLOR_GRAY2BGR);
        panels.push_back(labelImage(colorCleaned, "Cleaned"));
    }

    cv::Mat combined;
    cv::hconcat(panels, combined);
    cv::imwrite(filename, combined);
    std::cout << "[Saved] " << filename << "\n";
}