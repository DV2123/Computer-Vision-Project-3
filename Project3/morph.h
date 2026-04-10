#pragma once
#include <opencv2/opencv.hpp>

// ─────────────────────────────────────────────────────────────────────────────
// TASK 2 — Morphological cleanup
//
// Strategy (applied in order):
//   1. OPEN  (erode → dilate, 3×3 ellipse, 2 iters)
//        → removes salt-and-pepper noise and tiny stray background pixels
//   2. CLOSE (dilate → erode, 5×5 ellipse, 2 iters)
//        → fills small holes and cracks inside the object body
//   3. DILATE (3×3 ellipse, 1 iter)
//        → recovers edge pixels slightly lost during the opening step
//
// Elliptical kernels preserve curved boundaries better than rectangular ones.
// ─────────────────────────────────────────────────────────────────────────────
inline cv::Mat morphCleanup(const cv::Mat& binary)
{
    cv::Mat kernelSmall = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(3, 3));

    cv::Mat kernelMed = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(5, 5));

    cv::Mat result;

    // Step 1 – Opening: kill noise / stray pixels
    cv::morphologyEx(binary, result, cv::MORPH_OPEN, kernelSmall,
        cv::Point(-1, -1), 2);

    // Step 2 – Closing: fill holes inside the object
    cv::morphologyEx(result, result, cv::MORPH_CLOSE, kernelMed,
        cv::Point(-1, -1), 2);

    // Step 3 – Single dilation: recover lost edge detail
    cv::dilate(result, result, kernelSmall, cv::Point(-1, -1), 1);

    return result;
}