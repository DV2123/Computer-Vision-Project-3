#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <algorithm>

#include "threshold.h"
#include "morph.h"
#include "segments.h"
#include "features.h"
#include "training.h"
#include "classifier.h"
#include "confusion.h"
#include "embedding.h"
#include "utils.h"

int main(int argc, char* argv[])
{
    const std::string DB_PATH = "object_db.csv";
    const std::string CNN_DB_PATH = "cnn_db.csv";
    const std::string ONNX_PATH = "resnet18-v2-7.onnx";

    const std::vector<cv::Scalar> palette = buildColorPalette();
    int                           colorIdx = 0;
    std::vector<RegionInfo>       prevRegions;

    // ── Hand-built feature classifier (Tasks 1-8) ────────────────────────────
    std::vector<TrainingSample>   database = loadDatabase(DB_PATH);
    Classifier                    classifier(database);
    ConfusionMatrix               confMatrix;

    // ── CNN one-shot classifier (Task 9) ─────────────────────────────────────
    CNNClassifier cnnClassifier;
    bool          cnnMode = false;
    bool          cnnReady = false;

    cnnReady = cnnClassifier.loadModel(ONNX_PATH);
    if (cnnReady)
        cnnClassifier.loadDb(CNN_DB_PATH);
    else
        std::cout << "[CNN] resnet18-v2-7.onnx not found — CNN mode disabled.\n"
        << "      Place resnet18-v2-7.onnx next to the .exe to enable.\n";

    cv::VideoCapture cap;

    // ── Still-image mode ──────────────────────────────────────────────────────
    if (argc > 1)
    {
        std::string src(argv[1]);
        std::string ext = src.substr(src.find_last_of('.') + 1);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        if (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp")
        {
            cv::Mat img = cv::imread(src);
            if (img.empty())
            {
                std::cerr << "Error: cannot open image " << src << "\n";
                return -1;
            }

            cv::Mat binary = customThreshold(img);
            cv::Mat cleaned = morphCleanup(binary);
            auto    regions = findRegions(cleaned);
            assignStableColors(regions, prevRegions, palette, colorIdx);
            cv::Mat regionMap = drawRegionMap(cleaned, regions, img);

            cv::Mat overlay = img.clone();
            cv::Mat labels, stats, centroids;
            cv::connectedComponentsWithStats(cleaned, labels, stats,
                centroids, 8, CV_32S);

            for (auto& r : regions)
            {
                if (r.touchesBorder) continue;
                FeatureVec     fv = computeFeatures(labels, r);
                cv::Mat        mask = extractRegionMask(labels, r.id);
                OBBResult      obb = computeOBB(mask);

                ClassifyResult res = cnnReady && cnnClassifier.isReady()
                    ? cnnClassifier.classify(img, obb)
                    : classifier.classify(fv);

                drawFeatureOverlay(overlay, obb, fv, r.color);
                drawClassificationResult(overlay, obb, res);
                std::cout << "Region " << r.id
                    << " -> " << res.label
                    << "  dist=" << res.distance << "\n";
            }

            cv::imshow("Original", img);
            cv::imshow("Threshold", binary);
            cv::imshow("Cleaned", cleaned);
            cv::imshow("Regions", regionMap);
            cv::imshow("Classification", overlay);
            saveSeparatePanels("report_still", img, binary,
                cleaned, regionMap, overlay);
            cv::waitKey(0);
            return 0;
        }
        cap.open(src);
    }
    else
    {
        cap.open(0);
    }

    if (!cap.isOpened())
    {
        std::cerr << "Error: cannot open video source.\n";
        return -1;
    }

    // ── Video writer ──────────────────────────────────────────────────────────
    cv::VideoWriter demoWriter;
    bool            isRecording = false;
    int             demoCount = 0;

    auto startRecording = [&](const cv::Size& sz)
        {
            std::string fname = "demo_" + std::to_string(demoCount++) + ".avi";
            demoWriter.open(fname,
                cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                20.0, sz, true);
            if (demoWriter.isOpened())
            {
                isRecording = true;
                std::cout << "[Demo] Recording -> " << fname << "\n";
            }
            else std::cerr << "[Demo] ERROR: could not open writer.\n";
        };

    auto stopRecording = [&]()
        {
            demoWriter.release();
            isRecording = false;
            std::cout << "[Demo] Recording stopped.\n";
        };

    std::cout << "Controls:\n"
        << "  Q / ESC  - quit\n"
        << "  S        - save panel images (report_X in hand, cnn_X in CNN mode)\n"
        << "  O        - save multi-object image\n"
        << "  N        - capture hand-feature training sample\n"
        << "  E        - capture CNN one-shot sample (Task 9)\n"
        << "  C        - toggle CNN mode / hand-feature mode\n"
        << "  D        - print hand-feature database\n"
        << "  R        - reload databases + classifiers\n"
        << "  T        - evaluate object (records to confusion matrix)\n"
        << "  M        - save confusion matrix (hand or CNN depending on mode)\n"
        << "  V        - toggle demo recording\n"
        << "  +/-      - adjust threshold nudge\n";

    int         manualNudge = -1;
    int         reportCount = 0;
    int         multiCount = 0;
    bool        printFeats = false;
    std::string trainStatus = "DB=" + std::to_string(database.size()) + " samples";
    std::string evalStatus = "";

    cv::Mat frame, binary, cleaned, regionMap, overlay;

    while (true)
    {
        cap >> frame;
        if (frame.empty()) break;

        // ── Pipeline ──────────────────────────────────────────────────────────
        binary = customThreshold(frame, manualNudge);
        cleaned = morphCleanup(binary);
        auto regions = findRegions(cleaned);
        assignStableColors(regions, prevRegions, palette, colorIdx);
        regionMap = drawRegionMap(cleaned, regions, frame);
        prevRegions = regions;

        cv::Mat labels, stats, centroids;
        cv::connectedComponentsWithStats(cleaned, labels, stats,
            centroids, 8, CV_32S);

        // ── Classification overlay ─────────────────────────────────────────────
        overlay = frame.clone();
        ClassifyResult lastResult;
        lastResult.label = "none";
        lastResult.isUnknown = true;
        OBBResult lastObb;

        for (auto& r : regions)
        {
            if (r.touchesBorder) continue;

            FeatureVec fv = computeFeatures(labels, r);
            cv::Mat    mask = extractRegionMask(labels, r.id);
            OBBResult  obb = computeOBB(mask);
            lastObb = obb;

            ClassifyResult res;
            if (cnnMode && cnnReady && cnnClassifier.isReady())
                res = cnnClassifier.classify(frame, obb);
            else
                res = classifier.classify(fv);

            lastResult = res;

            drawFeatureOverlay(overlay, obb, fv, r.color);
            drawClassificationResult(overlay, obb, res);

            if (printFeats)
            {
                printFeatureVec("Region " + std::to_string(r.id), fv);
                std::cout << "  -> " << res.label
                    << "  dist=" << res.distance << "\n";
            }
        }
        printFeats = false;

        // ── Status banners ────────────────────────────────────────────────────
        std::string modeStr = (cnnMode && cnnReady)
            ? "CNN-MODE  CNN_DB="
            + std::to_string(cnnClassifier.db.size())
            : trainStatus;
        drawTrainingBanner(overlay, modeStr);

        if (!evalStatus.empty())
        {
            cv::Mat bar = overlay(cv::Rect(0, 42, overlay.cols, 36));
            bar *= 0.4;
            cv::putText(overlay,
                "EVAL: " + evalStatus
                + "  Acc=" + [&] {
                    std::ostringstream o;
                    o << std::fixed << std::setprecision(1)
                        << confMatrix.accuracy() << "%";
                    return o.str(); }(),
                        cv::Point(8, 68),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        cv::Scalar(255, 200, 0), 1, cv::LINE_AA);
        }

        if (isRecording)
        {
            cv::circle(overlay, cv::Point(overlay.cols - 20, 20),
                10, cv::Scalar(0, 0, 220), cv::FILLED);
            cv::putText(overlay, "REC",
                cv::Point(overlay.cols - 55, 26),
                cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(0, 0, 220), 2);
        }

        // ── Windows ───────────────────────────────────────────────────────────
        cv::imshow("Original", frame);

        {
            cv::Mat dispThresh;
            cv::cvtColor(binary, dispThresh, cv::COLOR_GRAY2BGR);
            cv::Mat grayFrame;
            cv::cvtColor(frame, grayFrame, cv::COLOR_BGR2GRAY);
            int dynT = computeIsodataThreshold(grayFrame);
            cv::putText(dispThresh,
                "DynThresh: " + std::to_string(dynT)
                + "  Nudge: " + std::to_string(manualNudge),
                cv::Point(10, 55),
                cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 200, 0), 2);
            cv::imshow("Threshold", dispThresh);
        }

        {
            cv::Mat dispClean;
            cv::cvtColor(cleaned, dispClean, cv::COLOR_GRAY2BGR);
            cv::putText(dispClean, "Cleaned (Open -> Close -> Dilate)",
                cv::Point(10, 55),
                cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 200, 0), 2);
            cv::imshow("Cleaned", dispClean);
        }

        {
            cv::Mat dispRegion = regionMap.clone();
            cv::putText(dispRegion,
                "Regions: " + std::to_string(regions.size()),
                cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(255, 255, 255), 2);
            cv::imshow("Regions", dispRegion);
        }

        cv::imshow("Classification", overlay);

        if (isRecording && demoWriter.isOpened())
            demoWriter.write(overlay);

        // ── Key handling ──────────────────────────────────────────────────────
        char key = static_cast<char>(cv::waitKey(30));
        if (key == 'q' || key == 'Q' || key == 27)
        {
            if (isRecording) stopRecording();
            break;
        }

        // ── S: save panel images (prefix by mode) ─────────────────────────────
        if (key == 's' || key == 'S')
        {
            std::string prefix = (cnnMode && cnnReady) ? "cnn_" : "report_";
            std::string base = prefix + std::to_string(reportCount++);
            saveSeparatePanels(base, frame, binary, cleaned,
                regionMap, overlay);
            std::cout << "[Saved] Mode=" << (cnnMode ? "CNN" : "Hand")
                << "  base=" << base << "\n";
        }

        // ── O: save multi-object image ─────────────────────────────────────────
        if (key == 'o' || key == 'O')
        {
            if (regions.size() < 2)
                std::cout << "[Multi] Place 2-3 objects first! Seeing "
                << regions.size() << " region(s).\n";
            else
            {
                std::string base = "multi_" + std::to_string(multiCount++);
                saveSeparatePanels(base, frame, binary, cleaned,
                    regionMap, overlay);
                std::cout << "[Multi] Saved: " << base << "_*.png  ("
                    << regions.size() << " objects)\n";
            }
        }

        if (key == 'p' || key == 'P') printFeats = true;

        if (key == 'd' || key == 'D')
        {
            database = loadDatabase(DB_PATH);
            printDatabase(database);
        }

        // ── N: hand-feature training ──────────────────────────────────────────
        if (key == 'n' || key == 'N')
        {
            bool saved = collectSample(DB_PATH, labels, regions);
            if (saved)
            {
                database = loadDatabase(DB_PATH);
                classifier.reload(database);
                trainStatus = "Saved! DB=" + std::to_string(database.size())
                    + " samples";
            }
            else trainStatus = "Not saved — try again";
        }

        // ── E: CNN one-shot training ──────────────────────────────────────────
        if (key == 'e' || key == 'E')
        {
            if (!cnnReady)
            {
                std::cout << "[CNN] Model not loaded. Place resnet18-v2-7.onnx "
                    "next to the .exe.\n";
            }
            else if (regions.empty())
            {
                std::cout << "[CNN] No region detected.\n";
            }
            else
            {
                std::cout << "[CNN] Enter label for CNN sample: ";
                std::string label;
                std::getline(std::cin, label);
                label.erase(0, label.find_first_not_of(" \t\r\n"));
                label.erase(label.find_last_not_of(" \t\r\n") + 1);
                if (!label.empty())
                {
                    cnnClassifier.addSample(label, frame, lastObb);
                    cnnClassifier.saveDb(CNN_DB_PATH);
                }
            }
        }

        // ── C: toggle CNN / hand-feature mode ─────────────────────────────────
        if (key == 'c' || key == 'C')
        {
            if (!cnnReady)
                std::cout << "[CNN] Cannot switch — model not loaded.\n";
            else
            {
                cnnMode = !cnnMode;
                // Reset confusion matrix when switching modes
                confMatrix = ConfusionMatrix();
                evalStatus = "";
                std::cout << "[Mode] Switched to: "
                    << (cnnMode ? "CNN one-shot" : "Hand-built features")
                    << "  (confusion matrix reset)\n";
            }
        }

        if (key == 'r' || key == 'R')
        {
            database = loadDatabase(DB_PATH);
            classifier.reload(database);
            if (cnnReady) cnnClassifier.loadDb(CNN_DB_PATH);
            trainStatus = "Reloaded. DB=" + std::to_string(database.size())
                + " samples";
        }

        // ── T: evaluate current frame ─────────────────────────────────────────
        if (key == 't' || key == 'T')
        {
            if (lastResult.label == "none")
            {
                std::cout << "[Eval] No object detected.\n";
            }
            else
            {
                std::cout << "[Eval] Mode      : "
                    << (cnnMode ? "CNN one-shot" : "Hand-built features")
                    << "\n"
                    << "[Eval] Predicted : " << lastResult.label << "\n"
                    << "[Eval] Distance  : " << lastResult.distance << "\n"
                    << "[Eval] Enter TRUE label: ";
                std::string trueLabel;
                std::getline(std::cin, trueLabel);
                trueLabel.erase(0, trueLabel.find_first_not_of(" \t\r\n"));
                trueLabel.erase(trueLabel.find_last_not_of(" \t\r\n") + 1);
                if (!trueLabel.empty())
                {
                    confMatrix.record(trueLabel, lastResult.label);
                    evalStatus = (cnnMode ? "[CNN] " : "[Hand] ")
                        + std::string("true=") + trueLabel
                        + " pred=" + lastResult.label
                        + (trueLabel == lastResult.label ? " v" : " x");
                }
            }
        }

        // ── M: save confusion matrix (named by mode) ──────────────────────────
        if (key == 'm' || key == 'M')
        {
            std::string matrixBase = (cnnMode && cnnReady)
                ? "confusion_matrix_cnn"
                : "confusion_matrix_hand";
            confMatrix.print();
            confMatrix.saveImage(matrixBase + ".png");
            confMatrix.saveCsv(matrixBase + ".csv");
            cv::Mat cmImg = cv::imread(matrixBase + ".png");
            if (!cmImg.empty())
                cv::imshow("Confusion Matrix", cmImg);
            std::cout << "[Saved] " << matrixBase << ".png / .csv\n";
        }

        if (key == 'v' || key == 'V')
        {
            if (!isRecording) startRecording(overlay.size());
            else              stopRecording();
        }

        if (key == '+' || key == '=')
        {
            manualNudge = (manualNudge < 0) ? 130 : std::min(254, manualNudge + 5);
            std::cout << "Nudge: " << manualNudge << "\n";
        }
        if (key == '-' || key == '_')
        {
            manualNudge = std::max(-1, manualNudge - 5);
            std::cout << "Nudge: " << manualNudge << "\n";
        }
    }

    // Auto-save on exit
    if (confMatrix.total > 0)
    {
        std::string matrixBase = (cnnMode && cnnReady)
            ? "confusion_matrix_cnn"
            : "confusion_matrix_hand";
        std::cout << "\n[Eval] Final results:\n";
        confMatrix.print();
        confMatrix.saveImage(matrixBase + ".png");
        confMatrix.saveCsv(matrixBase + ".csv");
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}