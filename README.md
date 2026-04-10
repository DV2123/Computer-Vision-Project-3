README - Project 3: Real-Time Object Recognition System

Authors
- Name: Divya Vinaybhai Patel
- Group members: None (solo submission)

Video Links
- System Demo (Task 8): https://drive.google.com/file/d/1DplvdtUy_0bCN4Ya6BWD5k-V-avSaNtI/view?usp=sharing

Environment
- Operating System: Windows 11
- IDE: Visual Studio 2022
- Language Standard: C++14
- Dependencies: OpenCV 4.x (with DNN module)

Prerequisites
- OpenCV 4.x installed and linked in the Visual Studio project
- resnet18-v2-7.onnx placed in the same directory as the compiled .exe (CNN mode only)
  Download from: https://github.com/onnx/models

Building
1. Open Project3.sln in Visual Studio 2022
2. Set configuration to Release x64
3. Build -> Build Solution (Ctrl+Shift+B)

Running
- Webcam (live mode):     Project3.exe
- Still image:            Project3.exe path\to\image.png   (jpg, jpeg, png, bmp supported)
- Video file:             Project3.exe path\to\video.mp4

Keyboard Controls
  Q / ESC  - Quit
  S        - Save panel images (report_X_*.png hand mode / cnn_X_*.png CNN mode)
  O        - Save multi-object panels (place 2-3 objects first)
  N        - Capture hand-feature training sample (prompts for label in console)
  E        - Capture CNN one-shot sample (prompts for label in console)
  C        - Toggle CNN / hand-feature mode (resets confusion matrix)
  D        - Print hand-feature database to console
  R        - Reload databases and classifiers from disk
  T        - Evaluate current frame (prompts for true label, records to confusion matrix)
  M        - Save confusion matrix as .png and .csv
  V        - Toggle demo video recording (demo_X.avi, MJPG, 20 fps)
  + / =    - Increase threshold nudge by 5
  - / _    - Decrease threshold nudge by 5

Instructions for Running - Hand-Built Classifier (Tasks 1-8)
1. Place one object on a plain white background under the webcam
2. Press N, type a label (e.g. pen), press Enter
3. Repeat at different orientations (0, 30, 45, 60, 90 degrees) per object
4. Repeat for all five objects: pen, earphone case, wallet, phone, mouse
5. Samples are appended to object_db.csv automatically
6. Press R to reload the classifier without restarting
7. To evaluate: press T, type the correct label when prompted
8. Press M to export the confusion matrix to confusion_matrix_hand.png and .csv

Instructions for Running - CNN One-Shot Classifier (Task 9)
1. Place resnet18-v2-7.onnx next to Project3.exe (required)
2. Place one object under the webcam
3. Press E, type a label, press Enter (only one sample per class is needed)
4. Repeat for all five objects: pen, earphone case, wallet, phone, mouse
5. Embeddings are saved to cnn_db.csv automatically
6. Press C to switch to CNN mode and confirm the CNN-MODE banner appears
7. To evaluate: press T, type the correct label when prompted
8. Press M to export the confusion matrix to confusion_matrix_cnn.png and .csv

Output Files
- object_db.csv                  : Hand-built feature training database
- cnn_db.csv                     : CNN embedding database (512-dim per class)
- report_X_original.png          : Saved original frame panel
- report_X_threshold.png         : Saved threshold panel
- report_X_cleaned.png           : Saved morphology panel
- report_X_regions.png           : Saved region map panel
- report_X_classification.png    : Saved classification overlay panel
- cnn_X_*.png                    : Same five panels saved in CNN mode
- multi_X_*.png                  : Multi-object scene panels
- confusion_matrix_hand.png/.csv : Hand classifier confusion matrix
- confusion_matrix_cnn.png/.csv  : CNN classifier confusion matrix
- demo_X.avi                     : Recorded demo video

Extensions
No extensions were completed beyond the base project requirements (Tasks 1-9).

Time Travel Days
I am 6 days late to submit.