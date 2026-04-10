#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#include <fstream>
#include <sstream>
#include <iostream>
#include "features.h"

// ─────────────────────────────────────────────────────────────────────────────
// TASK 9 — One-Shot Classification using ResNet18-v2 CNN Embeddings
// ─────────────────────────────────────────────────────────────────────────────

struct EmbeddingSample
{
    std::string        label;
    std::vector<float> embedding;
};

inline cv::Mat preprocessRegion(const cv::Mat& bgrFrame,
    const OBBResult& obb,
    int outputSize = 224)
{
    cv::Point2f centre(static_cast<float>(obb.cx),
        static_cast<float>(obb.cy));
    double  angleDeg = obb.theta * 180.0 / CV_PI;
    cv::Mat rot = cv::getRotationMatrix2D(centre, angleDeg, 1.0);
    cv::Mat rotated;
    cv::warpAffine(bgrFrame, rotated, rot, bgrFrame.size(),
        cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    float halfW = static_cast<float>(obb.obbW);
    float halfH = static_cast<float>(obb.obbH);
    float pad = std::max(halfW, halfH) * 0.1f;
    float x = centre.x - halfW - pad;
    float y = centre.y - halfH - pad;
    float w = 2.0f * halfW + 2.0f * pad;
    float h = 2.0f * halfH + 2.0f * pad;

    x = std::max(0.0f, x);
    y = std::max(0.0f, y);
    w = std::min(w, static_cast<float>(rotated.cols) - x);
    h = std::min(h, static_cast<float>(rotated.rows) - y);

    if (w < 4 || h < 4)
        return cv::Mat::zeros(outputSize, outputSize, CV_8UC3);

    cv::Mat roi = rotated(cv::Rect(static_cast<int>(x), static_cast<int>(y),
        static_cast<int>(w), static_cast<int>(h)));
    cv::Mat resized;
    cv::resize(roi, resized, cv::Size(outputSize, outputSize),
        0, 0, cv::INTER_LINEAR);
    return resized;
}

// ─────────────────────────────────────────────────────────────────────────────
// Find the global average pool layer name automatically.
// Searches layer names for known patterns used by different ONNX exports.
// Falls back to the second-to-last layer if none match.
// ─────────────────────────────────────────────────────────────────────────────
inline std::string findPoolLayerName(cv::dnn::Net& net)
{
    std::vector<std::string> names = net.getLayerNames();

    // Print ALL layer names so you can see exactly what's available
    std::cout << "[CNN] All layer names (" << names.size() << "):\n";
    for (const auto& n : names)
        std::cout << "       " << n << "\n";

    // Known patterns for avgpool in various ResNet18 ONNX exports
    std::vector<std::string> candidates = {
        "resnetv22_pool1_fwd",   // MXNet ResNet18-v2
        "avgpool",               // PyTorch ResNet18
        "GlobalAveragePool_0",   // generic ONNX export
        "global_average_pooling" // alternative
    };

    for (const auto& candidate : candidates)
    {
        for (const auto& name : names)
        {
            if (name == candidate)
            {
                std::cout << "[CNN] Using pool layer: " << name << "\n";
                return name;
            }
        }
    }

    // Fallback: use second-to-last layer (before final FC)
    if (names.size() >= 2)
    {
        std::string fallback = names[names.size() - 2];
        std::cout << "[CNN] No known pool layer found. "
            << "Using second-to-last: " << fallback << "\n";
        return fallback;
    }

    // Last resort
    std::string last = names.back();
    std::cout << "[CNN] Using last layer: " << last << "\n";
    return last;
}

inline std::vector<float> computeCNNEmbedding(cv::dnn::Net& net,
    const cv::Mat& roi224,
    const std::string& layerName)
{
    cv::Mat blob = cv::dnn::blobFromImage(
        roi224,
        1.0 / 255.0,
        cv::Size(224, 224),
        cv::Scalar(0.485 * 255, 0.456 * 255, 0.406 * 255),
        true,
        false);

    net.setInput(blob);
    cv::Mat out = net.forward(layerName);

    std::vector<float> embedding(out.begin<float>(), out.end<float>());
    return embedding;
}

inline double ssdDistance(const std::vector<float>& a,
    const std::vector<float>& b)
{
    double sum = 0.0;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
    {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

struct CNNClassifier
{
    cv::dnn::Net                 net;
    std::vector<EmbeddingSample> db;
    double                       unknownThreshold;
    bool                         loaded = false;
    std::string                  poolLayer;  // resolved at load time

    bool loadModel(const std::string& onnxPath,
        double threshold = 50000.0)
    {
        unknownThreshold = threshold;
        try
        {
            net = cv::dnn::readNetFromONNX(onnxPath);
            loaded = true;
            poolLayer = findPoolLayerName(net);  // auto-detect correct layer
            std::cout << "[CNN] Loaded " << onnxPath
                << "  pool layer = \"" << poolLayer << "\"\n";
        }
        catch (const cv::Exception& e)
        {
            std::cerr << "[CNN] ERROR: " << e.what() << "\n";
            loaded = false;
        }
        return loaded;
    }

    bool isReady() const { return loaded && !db.empty(); }

    void addSample(const std::string& label,
        const cv::Mat& bgrFrame,
        const OBBResult& obb)
    {
        if (!loaded) { std::cerr << "[CNN] Model not loaded.\n"; return; }

        cv::Mat roi = preprocessRegion(bgrFrame, obb);
        auto    embedding = computeCNNEmbedding(net, roi, poolLayer);

        for (auto& s : db)
        {
            if (s.label == label)
            {
                s.embedding = embedding;
                std::cout << "[CNN] Updated \"" << label << "\"\n";
                return;
            }
        }
        db.push_back({ label, embedding });
        std::cout << "[CNN] Added \"" << label
            << "\"  (DB=" << db.size() << ")\n";
    }

    ClassifyResult classify(const cv::Mat& bgrFrame, const OBBResult& obb)
    {
        ClassifyResult result;
        result.label = "unknown";
        result.distance = std::numeric_limits<double>::max();
        result.isUnknown = true;
        if (!loaded || db.empty()) return result;

        cv::Mat roi = preprocessRegion(bgrFrame, obb);
        auto    queryEmb = computeCNNEmbedding(net, roi, poolLayer);

        for (const auto& s : db)
        {
            double dist = ssdDistance(queryEmb, s.embedding);
            if (dist < result.distance)
            {
                result.distance = dist;
                result.label = s.label;
            }
        }
        result.isUnknown = (result.distance > unknownThreshold);
        if (result.isUnknown) result.label = "unknown";
        return result;
    }

    void saveDb(const std::string& path) const
    {
        std::ofstream f(path);
        if (!f.is_open()) return;
        for (const auto& s : db)
        {
            f << s.label;
            for (float v : s.embedding) f << "," << v;
            f << "\n";
        }
        std::cout << "[CNN] Saved DB -> " << path << "\n";
    }

    void loadDb(const std::string& path)
    {
        db.clear();
        std::ifstream f(path);
        if (!f.is_open()) return;
        std::string line;
        while (std::getline(f, line))
        {
            if (line.empty()) continue;
            std::istringstream       ss(line);
            std::string              token;
            std::vector<std::string> tokens;
            while (std::getline(ss, token, ','))
                tokens.push_back(token);
            if (tokens.size() < 2) continue;
            EmbeddingSample s;
            s.label = tokens[0];
            for (size_t i = 1; i < tokens.size(); ++i)
                s.embedding.push_back(std::stof(tokens[i]));
            db.push_back(s);
        }
        std::cout << "[CNN] Loaded " << db.size()
            << " CNN samples from " << path << "\n";
    }
};