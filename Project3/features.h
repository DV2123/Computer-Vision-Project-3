#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <cmath>
#include "segments.h"

// ─────────────────────────────────────────────────────────────────────────────
// TASK 4 — Region Feature Extraction
//
// Feature vector (all translation, scale, and rotation invariant):
//  [0] percentFilled  – area / OBB area          (how full the box is)
//  [1] hwRatio        – longer / shorter OBB side (elongation)
//  [2] compactness    – 4π·area / perimeter²      (circle=1, spiky<1)
//  [3] hu0            – log-scaled Hu moment 0
//  [4] hu1            – log-scaled Hu moment 1
//  [5] hu2            – log-scaled Hu moment 2
// ─────────────────────────────────────────────────────────────────────────────

struct FeatureVec
{
    double percentFilled; // [0]
    double hwRatio;       // [1]
    double compactness;   // [2]  ← NEW: separates mouse vs earphonecase
    double hu[3];         // [3..5]

    std::vector<double> toVector() const
    {
        return { percentFilled, hwRatio, compactness, hu[0], hu[1], hu[2] };
    }
};

inline double logScale(double v)
{
    if (v == 0.0) return 0.0;
    return (v > 0 ? 1.0 : -1.0) * std::log10(std::abs(v) + 1e-10);
}

inline cv::Mat extractRegionMask(const cv::Mat& labelMap, int regionId)
{
    cv::Mat mask = cv::Mat::zeros(labelMap.size(), CV_8UC1);
    for (int r = 0; r < labelMap.rows; ++r)
        for (int c = 0; c < labelMap.cols; ++c)
            if (labelMap.at<int>(r, c) == regionId)
                mask.at<uchar>(r, c) = 255;
    return mask;
}

struct OBBResult
{
    double cx, cy;
    double theta;
    double obbW;
    double obbH;
    cv::RotatedRect rrect;
};

inline OBBResult computeOBB(const cv::Mat& regionMask)
{
    cv::Moments m = cv::moments(regionMask, true);

    OBBResult res;
    res.cx = (m.m00 > 0) ? m.m10 / m.m00 : 0.0;
    res.cy = (m.m00 > 0) ? m.m01 / m.m00 : 0.0;

    double mu20 = m.mu20 / (m.m00 + 1e-10);
    double mu02 = m.mu02 / (m.m00 + 1e-10);
    double mu11 = m.mu11 / (m.m00 + 1e-10);

    res.theta = 0.5 * std::atan2(2.0 * mu11, mu20 - mu02);

    double cosT = std::cos(res.theta);
    double sinT = std::sin(res.theta);

    double minP = 1e9, maxP = -1e9;
    double minQ = 1e9, maxQ = -1e9;

    for (int r = 0; r < regionMask.rows; ++r)
    {
        const uchar* row = regionMask.ptr<uchar>(r);
        for (int c = 0; c < regionMask.cols; ++c)
        {
            if (row[c] == 0) continue;
            double dx = c - res.cx;
            double dy = r - res.cy;
            double p = dx * cosT + dy * sinT;
            double q = -dx * sinT + dy * cosT;
            if (p < minP) minP = p;
            if (p > maxP) maxP = p;
            if (q < minQ) minQ = q;
            if (q > maxQ) maxQ = q;
        }
    }

    res.obbW = (maxP - minP) * 0.5;
    res.obbH = (maxQ - minQ) * 0.5;

    float wFull = static_cast<float>(maxP - minP);
    float hFull = static_cast<float>(maxQ - minQ);
    float angleDeg = static_cast<float>(res.theta * 180.0 / CV_PI);
    res.rrect = cv::RotatedRect(
        cv::Point2f(static_cast<float>(res.cx),
            static_cast<float>(res.cy)),
        cv::Size2f(wFull, hFull),
        angleDeg);

    return res;
}

// ─────────────────────────────────────────────────────────────────────────────
// Compute perimeter of a binary mask using contour arc length.
// ─────────────────────────────────────────────────────────────────────────────
inline double computePerimeter(const cv::Mat& mask)
{
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours,
        cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty()) return 1.0;
    double perim = 0.0;
    for (const auto& c : contours)
        perim += cv::arcLength(c, true);
    return std::max(perim, 1.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Compute the full feature vector for a region.
// ─────────────────────────────────────────────────────────────────────────────
inline FeatureVec computeFeatures(const cv::Mat& labelMap,
    const RegionInfo& region)
{
    cv::Mat   mask = extractRegionMask(labelMap, region.id);
    OBBResult obb = computeOBB(mask);

    double obbArea = (2.0 * obb.obbW) * (2.0 * obb.obbH);

    FeatureVec fv;

    // [0] Percent filled
    fv.percentFilled = (obbArea > 0)
        ? static_cast<double>(region.area) / obbArea
        : 0.0;

    // [1] H/W ratio — always >= 1
    double ww = 2.0 * obb.obbW;
    double hh = 2.0 * obb.obbH;
    double longer = std::max(ww, hh);
    double shorter = std::min(ww, hh);
    fv.hwRatio = (shorter > 0) ? longer / shorter : 1.0;

    // [2] Compactness = 4π·area / perimeter²
    // Circle ≈ 1.0,  rectangle ≈ 0.785,  spiky/complex shape < 0.5
    // mouse (smooth bump) > earphonecase (rectangular case with flat edges)
    double perim = computePerimeter(mask);
    fv.compactness = (4.0 * CV_PI * region.area) / (perim * perim);

    // [3..5] Log-scaled Hu moments 0-2
    cv::Moments mom = cv::moments(mask, true);
    double huArr[7];
    cv::HuMoments(mom, huArr);
    for (int i = 0; i < 3; ++i)
        fv.hu[i] = logScale(huArr[i]);

    return fv;
}

// ─────────────────────────────────────────────────────────────────────────────
// Draw OBB + primary axis + live feature values onto display.
// ─────────────────────────────────────────────────────────────────────────────
inline void drawFeatureOverlay(cv::Mat& display,
    const OBBResult& obb,
    const FeatureVec& fv,
    const cv::Scalar& color)
{
    // Primary axis
    double      axisLen = std::max(obb.obbW, obb.obbH) + 20.0;
    double      cosT = std::cos(obb.theta);
    double      sinT = std::sin(obb.theta);
    cv::Point2f cpt(static_cast<float>(obb.cx), static_cast<float>(obb.cy));
    cv::Point2f p1(static_cast<float>(obb.cx - axisLen * cosT),
        static_cast<float>(obb.cy - axisLen * sinT));
    cv::Point2f p2(static_cast<float>(obb.cx + axisLen * cosT),
        static_cast<float>(obb.cy + axisLen * sinT));
    cv::line(display, p1, p2, color, 2, cv::LINE_AA);
    cv::arrowedLine(display, cpt, p2, color, 2, cv::LINE_AA, 0, 0.15);

    // OBB
    cv::Point2f corners[4];
    obb.rrect.points(corners);
    for (int i = 0; i < 4; ++i)
        cv::line(display, corners[i], corners[(i + 1) % 4],
            color, 2, cv::LINE_AA);

    // Feature text
    int tx = static_cast<int>(obb.cx) + 10;
    int ty = static_cast<int>(obb.cy) - 10;
    auto fmt = [](double v) -> std::string
        {
            std::ostringstream o;
            o << std::fixed << std::setprecision(2) << v;
            return o.str();
        };
    cv::putText(display, "Fill: " + fmt(fv.percentFilled),
        cv::Point(tx, ty), cv::FONT_HERSHEY_SIMPLEX,
        0.5, color, 1, cv::LINE_AA);
    cv::putText(display, "H/W:  " + fmt(fv.hwRatio),
        cv::Point(tx, ty + 18), cv::FONT_HERSHEY_SIMPLEX,
        0.5, color, 1, cv::LINE_AA);
    cv::putText(display, "Compact: " + fmt(fv.compactness),
        cv::Point(tx, ty + 36), cv::FONT_HERSHEY_SIMPLEX,
        0.5, color, 1, cv::LINE_AA);
}

// ─────────────────────────────────────────────────────────────────────────────
// Print a feature vector to stdout.
// ─────────────────────────────────────────────────────────────────────────────
inline void printFeatureVec(const std::string& label, const FeatureVec& fv)
{
    std::cout << "[Features] " << label << "\n"
        << "  percentFilled : " << fv.percentFilled << "\n"
        << "  hwRatio       : " << fv.hwRatio << "\n"
        << "  compactness   : " << fv.compactness << "\n"
        << "  hu[0] (log)   : " << fv.hu[0] << "\n"
        << "  hu[1] (log)   : " << fv.hu[1] << "\n"
        << "  hu[2] (log)   : " << fv.hu[2] << "\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// Save a 4-panel feature report image.
// ─────────────────────────────────────────────────────────────────────────────
inline void saveFeatureReport(const cv::Mat& overlay,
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
        lbl(overlay,    "Features"),
        lbl(colorBin,   "Threshold"),
        lbl(colorClean, "Cleaned"),
        lbl(regionMap,  "Regions")
    };

    cv::Mat combined;
    cv::hconcat(panels, combined);
    cv::imwrite(filename, combined);
    std::cout << "[Saved] " << filename << "\n";
}