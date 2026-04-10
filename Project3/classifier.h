#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#include <map>
#include <algorithm>
#include "features.h"
#include "training.h"

// ─────────────────────────────────────────────────────────────────────────────
// TASK 6 — Nearest-Neighbour Classification
//
// Distance metric: Scaled Euclidean
//   d = sqrt( sum_i [ (f1_i - f2_i) / stdev_i ]^2 )
//
// Per-feature standard deviations are computed from the training database
// once at startup and reused for every classification call.
//
// Unknown object detection: if the best distance exceeds a threshold the
// object is labelled "unknown" instead of the nearest match.
// ─────────────────────────────────────────────────────────────────────────────

struct ClassifyResult
{
    std::string label;        // predicted label ("unknown" if rejected)
    double      distance;     // scaled Euclidean distance to best match
    bool        isUnknown;    // true when distance > unknownThreshold
};

// ─────────────────────────────────────────────────────────────────────────────
// Compute per-feature standard deviations across the whole database.
// Returns a vector of stdev values (one per feature dimension).
// A minimum floor is applied so we never divide by zero.
// ─────────────────────────────────────────────────────────────────────────────
inline std::vector<double> computeStdDevs(
    const std::vector<TrainingSample>& db,
    double floor = 1e-6)
{
    const int DIMS = 6;
    std::vector<double> stdevs(DIMS, floor);

    if (db.size() < 2) return stdevs;

    // Compute means
    std::vector<double> means(DIMS, 0.0);
    for (const auto& s : db)
    {
        std::vector<double> v = s.features.toVector();
        for (int i = 0; i < DIMS; ++i)
            means[i] += v[i];
    }
    for (int i = 0; i < DIMS; ++i)
        means[i] /= static_cast<double>(db.size());

    // Compute variance
    std::vector<double> var(DIMS, 0.0);
    for (const auto& s : db)
    {
        std::vector<double> v = s.features.toVector();
        for (int i = 0; i < DIMS; ++i)
        {
            double diff = v[i] - means[i];
            var[i] += diff * diff;
        }
    }
    for (int i = 0; i < DIMS; ++i)
    {
        double sd = std::sqrt(var[i] / static_cast<double>(db.size()));
        stdevs[i] = std::max(sd, floor);
    }

    return stdevs;
}

// ─────────────────────────────────────────────────────────────────────────────
// Scaled Euclidean distance between two feature vectors.
// ─────────────────────────────────────────────────────────────────────────────
inline double scaledEuclidean(const std::vector<double>& a,
    const std::vector<double>& b,
    const std::vector<double>& stdevs)
{
    double sum = 0.0;
    for (int i = 0; i < static_cast<int>(a.size()); ++i)
    {
        double d = (a[i] - b[i]) / stdevs[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

// ─────────────────────────────────────────────────────────────────────────────
// Classifier: holds the database + precomputed stdevs.
// Construct once, call classify() per frame.
// ─────────────────────────────────────────────────────────────────────────────
struct Classifier
{
    std::vector<TrainingSample> db;
    std::vector<double>         stdevs;
    double                      unknownThreshold; // reject if dist > this

    // Construct from a loaded database.
    // unknownThreshold: tune higher to be more permissive, lower to flag more unknowns.
    explicit Classifier(const std::vector<TrainingSample>& database,
        double threshold = 8.0)
        : db(database)
        , stdevs(computeStdDevs(database))
        , unknownThreshold(threshold)
    {
    }

    bool isEmpty() const { return db.empty(); }

    // ── Classify one feature vector ──────────────────────────────────────────
    ClassifyResult classify(const FeatureVec& fv) const
    {
        ClassifyResult result;
        result.label = "unknown";
        result.distance = std::numeric_limits<double>::max();
        result.isUnknown = true;

        if (db.empty()) return result;

        std::vector<double> query = fv.toVector();

        for (const auto& s : db)
        {
            double dist = scaledEuclidean(query,
                s.features.toVector(),
                stdevs);
            if (dist < result.distance)
            {
                result.distance = dist;
                result.label = s.label;
            }
        }

        result.isUnknown = (result.distance > unknownThreshold);
        if (result.isUnknown)
            result.label = "unknown";

        return result;
    }

    // ── Reload database and recompute stdevs (call after adding new samples) ─
    void reload(const std::vector<TrainingSample>& newDb)
    {
        db = newDb;
        stdevs = computeStdDevs(newDb);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Draw the classification result on the display image.
//   - Green label  → known object
//   - Red label    → unknown object
// ─────────────────────────────────────────────────────────────────────────────
inline void drawClassificationResult(cv::Mat& display,
    const OBBResult& obb,
    const ClassifyResult& result)
{
    cv::Scalar color = result.isUnknown
        ? cv::Scalar(0, 0, 220)    // red  → unknown
        : cv::Scalar(0, 220, 0);   // green → known

    // Background pill behind the label for readability
    std::string distStr;
    {
        std::ostringstream oss;
        oss << std::fixed;
        oss.precision(2);
        oss << result.distance;
        distStr = oss.str();
    }

    std::string text = result.label + " (" + distStr + ")";

    int       baseline = 0;
    cv::Size  textSize = cv::getTextSize(text,
        cv::FONT_HERSHEY_SIMPLEX,
        0.75, 2, &baseline);

    cv::Point textOrg(static_cast<int>(obb.cx) - textSize.width / 2,
        static_cast<int>(obb.cy) - static_cast<int>(obb.obbH) - 12);

    // Clamp so the label stays inside the image
    textOrg.x = std::max(0, textOrg.x);
    textOrg.y = std::max(textSize.height + 4, textOrg.y);

    // Dark background rectangle
    cv::rectangle(display,
        cv::Point(textOrg.x - 4,
            textOrg.y - textSize.height - 4),
        cv::Point(textOrg.x + textSize.width + 4,
            textOrg.y + baseline + 2),
        cv::Scalar(20, 20, 20), cv::FILLED);

    // Label text
    cv::putText(display, text, textOrg,
        cv::FONT_HERSHEY_SIMPLEX, 0.75,
        color, 2, cv::LINE_AA);

    // Distance bar (thin line below the label)
    double barMaxDist = 12.0;
    double ratio = std::min(result.distance / barMaxDist, 1.0);
    int barW = static_cast<int>(ratio * textSize.width);
    cv::rectangle(display,
        cv::Point(textOrg.x, textOrg.y + baseline + 4),
        cv::Point(textOrg.x + barW, textOrg.y + baseline + 8),
        color, cv::FILLED);
}

// ─────────────────────────────────────────────────────────────────────────────
// Save a classification report image for one object (for the report).
// Panel: original+overlay | threshold | cleaned | region map
// ─────────────────────────────────────────────────────────────────────────────
inline void saveClassifyReport(const cv::Mat& overlay,
    const cv::Mat& binary,
    const cv::Mat& cleaned,
    const cv::Mat& regionMap,
    const std::string& filename)
{
    auto lbl = [](const cv::Mat& img, const std::string& txt) -> cv::Mat
        {
            cv::Mat out = img.clone();
            cv::putText(out, txt, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(0, 220, 0), 2);
            return out;
        };

    cv::Mat colorBin, colorClean;
    cv::cvtColor(binary, colorBin, cv::COLOR_GRAY2BGR);
    cv::cvtColor(cleaned, colorClean, cv::COLOR_GRAY2BGR);

    std::vector<cv::Mat> panels = {
        lbl(overlay,    "Classification"),
        lbl(colorBin,   "Threshold"),
        lbl(colorClean, "Cleaned"),
        lbl(regionMap,  "Regions")
    };

    cv::Mat combined;
    cv::hconcat(panels, combined);
    cv::imwrite(filename, combined);
    std::cout << "[Saved] " << filename << "\n";
}