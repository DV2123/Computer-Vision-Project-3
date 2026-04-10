#pragma once
#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <algorithm>

// ─────────────────────────────────────────────────────────────────────────────
// TASK 7 — Confusion Matrix
//
// Usage:
//   1. Press  T  to enter evaluation mode and type the TRUE label
//   2. The system classifies the current object automatically
//   3. The (trueLabel, predictedLabel) pair is recorded
//   4. Press  M  to print the confusion matrix to console + save as PNG
// ─────────────────────────────────────────────────────────────────────────────

struct ConfusionMatrix
{
    std::vector<std::string>              labels;      // ordered class names
    std::map<std::string,
        std::map<std::string, int>>       counts;      // counts[true][predicted]
    int                                   total = 0;

    // ── Register one (true, predicted) pair ──────────────────────────────────
    void record(const std::string& trueLabel,
        const std::string& predictedLabel)
    {
        // Add labels if not seen before
        auto addLabel = [&](const std::string& lbl)
            {
                if (std::find(labels.begin(), labels.end(), lbl) == labels.end())
                    labels.push_back(lbl);
            };
        addLabel(trueLabel);
        addLabel(predictedLabel);

        counts[trueLabel][predictedLabel]++;
        ++total;

        std::cout << "[Eval] true=" << trueLabel
            << "  predicted=" << predictedLabel
            << (trueLabel == predictedLabel ? "  ✓" : "  ✗") << "\n";
    }

    // ── Compute overall accuracy ──────────────────────────────────────────────
    double accuracy() const
    {
        if (total == 0) return 0.0;
        int correct = 0;
        for (const auto& lbl : labels)
        {
            auto it = counts.find(lbl);
            if (it == counts.end()) continue;
            auto it2 = it->second.find(lbl);
            if (it2 != it->second.end())
                correct += it2->second;
        }
        return static_cast<double>(correct) / total * 100.0;
    }

    // ── Print matrix to console ───────────────────────────────────────────────
    void print() const
    {
        if (labels.empty())
        {
            std::cout << "[Eval] No data recorded yet.\n";
            return;
        }

        std::cout << "\n[Confusion Matrix]  (rows=True, cols=Predicted)\n";
        std::cout << std::string(labels.size() * 12 + 18, '-') << "\n";

        // Header row
        std::cout << std::left << std::setw(18) << "True \\ Pred";
        for (const auto& lbl : labels)
            std::cout << std::setw(12) << lbl.substr(0, 11);
        std::cout << "\n" << std::string(labels.size() * 12 + 18, '-') << "\n";

        // Data rows
        for (const auto& trueL : labels)
        {
            std::cout << std::left << std::setw(18) << trueL.substr(0, 17);
            for (const auto& predL : labels)
            {
                int val = 0;
                auto it = counts.find(trueL);
                if (it != counts.end())
                {
                    auto it2 = it->second.find(predL);
                    if (it2 != it->second.end())
                        val = it2->second;
                }
                std::cout << std::setw(12) << val;
            }
            std::cout << "\n";
        }
        std::cout << std::string(labels.size() * 12 + 18, '-') << "\n";
        std::cout << "Total samples : " << total << "\n";
        std::cout << "Accuracy      : " << std::fixed
            << std::setprecision(1) << accuracy() << "%\n\n";
    }

    // ── Save matrix as a colour-coded PNG image ───────────────────────────────
    void saveImage(const std::string& filename) const
    {
        if (labels.empty()) return;

        const int N = static_cast<int>(labels.size());
        const int CELL = 80;   // pixels per cell
        const int HEADER = 120;  // left header column width
        const int TOP = 60;   // top header row height
        const int W = HEADER + N * CELL;
        const int H = TOP + N * CELL + 40; // +40 for accuracy footer

        cv::Mat img(H, W, CV_8UC3, cv::Scalar(245, 245, 245));

        // Find max off-diagonal for colour scaling
        int maxOff = 1;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                if (i != j)
                {
                    int v = 0;
                    auto it = counts.find(labels[i]);
                    if (it != counts.end())
                    {
                        auto it2 = it->second.find(labels[j]);
                        if (it2 != it->second.end()) v = it2->second;
                    }
                    maxOff = std::max(maxOff, v);
                }

        // Draw cells
        for (int i = 0; i < N; ++i)
        {
            for (int j = 0; j < N; ++j)
            {
                int val = 0;
                auto it = counts.find(labels[i]);
                if (it != counts.end())
                {
                    auto it2 = it->second.find(labels[j]);
                    if (it2 != it->second.end()) val = it2->second;
                }

                int x = HEADER + j * CELL;
                int y = TOP + i * CELL;

                cv::Scalar bgColor;
                if (i == j)
                {
                    // Diagonal: green shade (correct predictions)
                    int g = (val > 0) ? 180 : 230;
                    bgColor = cv::Scalar(180, g + 30, 180);
                }
                else if (val > 0)
                {
                    // Off-diagonal: red shade (misclassifications)
                    int intensity = 255 - static_cast<int>(
                        180.0 * val / maxOff);
                    bgColor = cv::Scalar(intensity, intensity, 255);
                }
                else
                {
                    bgColor = cv::Scalar(245, 245, 245);
                }

                cv::rectangle(img,
                    cv::Rect(x, y, CELL, CELL),
                    bgColor, cv::FILLED);
                cv::rectangle(img,
                    cv::Rect(x, y, CELL, CELL),
                    cv::Scalar(180, 180, 180), 1);

                // Cell value
                std::string valStr = std::to_string(val);
                int baseline = 0;
                cv::Size ts = cv::getTextSize(valStr,
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.7, 2, &baseline);
                cv::putText(img, valStr,
                    cv::Point(x + (CELL - ts.width) / 2,
                        y + (CELL + ts.height) / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(30, 30, 30), 2);
            }
        }

        // Column headers (predicted) — rotated text via transpose trick
        for (int j = 0; j < N; ++j)
        {
            std::string lbl = labels[j].substr(0, 9);
            int x = HEADER + j * CELL + CELL / 2 - 4;
            cv::putText(img, lbl,
                cv::Point(x, TOP - 8),
                cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(30, 30, 30), 1);
        }

        // Row headers (true)
        for (int i = 0; i < N; ++i)
        {
            std::string lbl = labels[i].substr(0, 13);
            cv::putText(img, lbl,
                cv::Point(4, TOP + i * CELL + CELL / 2 + 6),
                cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(30, 30, 30), 1);
        }

        // Title
        cv::putText(img, "Confusion Matrix  (True=rows, Pred=cols)",
            cv::Point(HEADER, 20),
            cv::FONT_HERSHEY_SIMPLEX, 0.55,
            cv::Scalar(0, 0, 0), 1);

        // Accuracy footer
        std::ostringstream oss;
        oss << "Accuracy: " << std::fixed << std::setprecision(1)
            << accuracy() << "%   (" << total << " samples)";
        cv::putText(img, oss.str(),
            cv::Point(HEADER, TOP + N * CELL + 28),
            cv::FONT_HERSHEY_SIMPLEX, 0.55,
            cv::Scalar(0, 100, 0), 1);

        cv::imwrite(filename, img);
        std::cout << "[Eval] Confusion matrix saved -> " << filename << "\n";
    }

    // ── Save matrix data to CSV ───────────────────────────────────────────────
    void saveCsv(const std::string& filename) const
    {
        std::ofstream f(filename);
        if (!f.is_open()) return;

        // Header
        f << "true\\predicted";
        for (const auto& lbl : labels) f << "," << lbl;
        f << "\n";

        // Rows
        for (const auto& trueL : labels)
        {
            f << trueL;
            for (const auto& predL : labels)
            {
                int val = 0;
                auto it = counts.find(trueL);
                if (it != counts.end())
                {
                    auto it2 = it->second.find(predL);
                    if (it2 != it->second.end()) val = it2->second;
                }
                f << "," << val;
            }
            f << "\n";
        }
        std::cout << "[Eval] Confusion matrix CSV saved -> " << filename << "\n";
    }
};