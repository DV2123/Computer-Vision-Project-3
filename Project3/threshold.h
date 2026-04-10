#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <algorithm>

// ─────────────────────────────────────────────────────────────────────────────
// TASK 1 — Thresholding
// ─────────────────────────────────────────────────────────────────────────────

// ISODATA (K=2 k-means) dynamic threshold on a 1/16 sample of pixels.
// Returns a grayscale threshold value between the two dominant cluster means.
inline int computeIsodataThreshold(const cv::Mat& gray)
{
    std::vector<uchar> samples;
    samples.reserve(gray.total() / 16 + 1);

    for (int r = 0; r < gray.rows; r += 4)
        for (int c = 0; c < gray.cols; c += 4)
            samples.push_back(gray.at<uchar>(r, c));

    float mean0 = 85.0f, mean1 = 170.0f;

    for (int iter = 0; iter < 50; ++iter)
    {
        double sum0 = 0, sum1 = 0;
        int    cnt0 = 0, cnt1 = 0;

        for (uchar v : samples)
        {
            float fv = static_cast<float>(v);
            if (std::abs(fv - mean0) <= std::abs(fv - mean1))
            {
                sum0 += v; ++cnt0;
            }
            else
            {
                sum1 += v; ++cnt1;
            }
        }

        float newMean0 = (cnt0 > 0) ? static_cast<float>(sum0 / cnt0) : mean0;
        float newMean1 = (cnt1 > 0) ? static_cast<float>(sum1 / cnt1) : mean1;

        if (std::abs(newMean0 - mean0) < 0.5f && std::abs(newMean1 - mean1) < 0.5f)
        {
            mean0 = newMean0;
            mean1 = newMean1;
            break;
        }
        mean0 = newMean0;
        mean1 = newMean1;
    }

    return static_cast<int>((mean0 + mean1) / 2.0f);
}

// Custom threshold using brightness (V) and saturation (S) from HSV.
// score = V - S  →  dark OR highly-saturated pixels score LOW → foreground.
// threshVal == -1  →  fully dynamic ISODATA threshold.
inline cv::Mat customThreshold(const cv::Mat& bgr, int threshVal = -1)
{
    cv::Mat blurred;
    cv::GaussianBlur(bgr, blurred, cv::Size(5, 5), 0);

    cv::Mat hsv;
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);

    cv::Mat score(bgr.size(), CV_8UC1);
    for (int r = 0; r < hsv.rows; ++r)
    {
        for (int c = 0; c < hsv.cols; ++c)
        {
            cv::Vec3b px = hsv.at<cv::Vec3b>(r, c);
            int       val = static_cast<int>(px[2]);
            int       sat = static_cast<int>(px[1]);

            int combined = val - sat;
            combined = std::max(0, std::min(255, combined));
            score.at<uchar>(r, c) = static_cast<uchar>(combined);
        }
    }

    int dynThresh = computeIsodataThreshold(score);
    int finalThresh = (threshVal < 0) ? dynThresh : (dynThresh + threshVal) / 2;

    cv::Mat binary;
    cv::threshold(score, binary, finalThresh, 255, cv::THRESH_BINARY_INV);
    return binary;
}