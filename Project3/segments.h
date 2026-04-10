#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <algorithm>
#include <cmath>

// ─────────────────────────────────────────────────────────────────────────────
// TASK 3 — Connected Components Segmentation
// ─────────────────────────────────────────────────────────────────────────────

struct RegionInfo
{
    int        id;
    int        area;
    double     cx, cy;
    int        x, y, w, h;
    bool       touchesBorder;
    cv::Scalar color;
};

// ─────────────────────────────────────────────────────────────────────────────
// Build a fixed 256-colour palette (generated once at startup).
// ─────────────────────────────────────────────────────────────────────────────
inline std::vector<cv::Scalar> buildColorPalette()
{
    std::vector<cv::Scalar> palette;
    palette.reserve(256);
    for (int i = 0; i < 256; ++i)
    {
        cv::Mat hsv(1, 1, CV_8UC3,
            cv::Scalar(static_cast<uchar>((i * 137) % 180), 200, 220));
        cv::Mat bgr;
        cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
        cv::Vec3b px = bgr.at<cv::Vec3b>(0, 0);
        palette.push_back(cv::Scalar(px[0], px[1], px[2]));
    }
    return palette;
}

// ─────────────────────────────────────────────────────────────────────────────
// Run connected components on the cleaned binary mask.
// Returns filtered, sorted RegionInfo list (largest first).
//
// borderMargin raised to 10px — gives real objects room near the frame edge.
// ─────────────────────────────────────────────────────────────────────────────
inline std::vector<RegionInfo> findRegions(const cv::Mat& cleaned,
    int minArea = 500,
    int maxRegions = 5,
    int borderMargin = 10)   // ← was 2
{
    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(
        cleaned, labels, stats, centroids, 8, CV_32S);

    int imgW = cleaned.cols;
    int imgH = cleaned.rows;

    std::vector<RegionInfo> regions;
    regions.reserve(numLabels);

    for (int i = 1; i < numLabels; ++i)
    {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < minArea) continue;

        RegionInfo r;
        r.id = i;
        r.area = area;
        r.cx = centroids.at<double>(i, 0);
        r.cy = centroids.at<double>(i, 1);
        r.x = stats.at<int>(i, cv::CC_STAT_LEFT);
        r.y = stats.at<int>(i, cv::CC_STAT_TOP);
        r.w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        r.h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        r.touchesBorder = (r.x <= borderMargin ||
            r.y <= borderMargin ||
            (r.x + r.w) >= (imgW - borderMargin) ||
            (r.y + r.h) >= (imgH - borderMargin));
        r.color = cv::Scalar(0);
        regions.push_back(r);
    }

    std::sort(regions.begin(), regions.end(),
        [](const RegionInfo& a, const RegionInfo& b)
        { return a.area > b.area; });

    if (static_cast<int>(regions.size()) > maxRegions)
        regions.resize(maxRegions);

    return regions;
}

// ─────────────────────────────────────────────────────────────────────────────
// Assign stable colours to regions by matching centroids to previous frame.
// ─────────────────────────────────────────────────────────────────────────────
inline void assignStableColors(std::vector<RegionInfo>& regions,
    const std::vector<RegionInfo>& prevRegions,
    const std::vector<cv::Scalar>& palette,
    int& nextColorIdx)
{
    std::vector<bool> prevUsed(prevRegions.size(), false);

    for (auto& r : regions)
    {
        double bestDist = 1e9;
        int    bestIdx = -1;

        for (int j = 0; j < static_cast<int>(prevRegions.size()); ++j)
        {
            if (prevUsed[j]) continue;
            double dx = r.cx - prevRegions[j].cx;
            double dy = r.cy - prevRegions[j].cy;
            double dist = std::sqrt(dx * dx + dy * dy);
            if (dist < bestDist) { bestDist = dist; bestIdx = j; }
        }

        if (bestIdx >= 0 && bestDist < 80.0)
        {
            r.color = prevRegions[bestIdx].color;
            prevUsed[bestIdx] = true;
        }
        else
        {
            r.color = palette[nextColorIdx % 256];
            nextColorIdx++;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Render the region map onto a colour image.
// ─────────────────────────────────────────────────────────────────────────────
inline cv::Mat drawRegionMap(const cv::Mat& cleaned,
    const std::vector<RegionInfo>& regions,
    const cv::Mat& bgr)
{
    cv::Mat labels, stats, centroids;
    cv::connectedComponentsWithStats(cleaned, labels, stats, centroids, 8, CV_32S);

    std::vector<int> idToIdx(512, -1);
    for (int i = 0; i < static_cast<int>(regions.size()); ++i)
        if (regions[i].id < 512)
            idToIdx[regions[i].id] = i;

    cv::Mat display;
    cv::addWeighted(bgr, 0.3, cv::Mat::zeros(bgr.size(), bgr.type()), 0.7, 0, display);

    for (int r = 0; r < labels.rows; ++r)
    {
        for (int c = 0; c < labels.cols; ++c)
        {
            int lbl = labels.at<int>(r, c);
            if (lbl <= 0 || lbl >= 512) continue;
            int idx = idToIdx[lbl];
            if (idx < 0) continue;
            const cv::Scalar& col = regions[idx].color;
            display.at<cv::Vec3b>(r, c) =
                cv::Vec3b(static_cast<uchar>(col[0]),
                    static_cast<uchar>(col[1]),
                    static_cast<uchar>(col[2]));
        }
    }

    for (int i = 0; i < static_cast<int>(regions.size()); ++i)
    {
        const RegionInfo& ri = regions[i];
        cv::Scalar        col = ri.touchesBorder
            ? cv::Scalar(80, 80, 80)
            : ri.color;

        cv::rectangle(display, cv::Rect(ri.x, ri.y, ri.w, ri.h), col, 2);
        cv::circle(display,
            cv::Point(static_cast<int>(ri.cx), static_cast<int>(ri.cy)),
            5, col, -1);

        std::string lbl = "R" + std::to_string(i + 1)
            + (ri.touchesBorder ? " [border]" : "")
            + " (" + std::to_string(ri.area) + "px)";
        cv::putText(display, lbl,
            cv::Point(ri.x, ri.y - 6),
            cv::FONT_HERSHEY_SIMPLEX, 0.55, col, 2);
    }

    return display;
}

// ─────────────────────────────────────────────────────────────────────────────
// Save a 4-panel report image: Original | Threshold | Cleaned | Region Map
// ─────────────────────────────────────────────────────────────────────────────
inline void saveSegmentReport(const cv::Mat& bgr,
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
        lbl(bgr,        "Original"),
        lbl(colorBin,   "Threshold"),
        lbl(colorClean, "Cleaned"),
        lbl(regionMap,  "Regions")
    };

    cv::Mat combined;
    cv::hconcat(panels, combined);
    cv::imwrite(filename, combined);
    std::cout << "[Saved] " << filename << "\n";
}