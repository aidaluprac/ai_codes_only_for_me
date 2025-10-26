http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4


# 🧪 Lab Exam Setup Guide

This document lists the setup requirements, dependencies, and VS Code compatibility for each lab exam question.

| No. | Question | Needs Extra Installations | Need any file? | Can Run Directly in VS Code? |
|-----|-----------|---------------------------|----------------|-------------------------------|
| **4** | Perform image processing operations such as converting to grayscale, blurring, and edge detection using OpenCV in Python. | `pip install opencv-python matplotlib` | `image.png` | ✅ Yes, runs perfectly in VS Code |
| **5** | Perform video processing operations using OpenCV and apply simple filters or transformations to each frame of the video stream. | `pip install opencv-python` | `input_video.mp4` | ✅ Yes |
| **6** | Build a Multi Layer Perceptron using PyTorch framework and train a model to perform image classification, convert the model into ONNX (Open Neural Network) format. | `pip install torch torchvision onnx onnxscript matplotlib` | ❌ No | ✅ Yes |
| **7** | Perform Speech to Text conversion using Word2Vec and PyTorch framework and input a `.wav` audio file to convert to text data. | `pip install torch torchaudio transformers librosa speechrecognition pydub` | `audio.wav` | ✅ Yes |
| **8** | Perform Transfer Learning using PyTorch framework on ResNet18 pretrained model to fit CIFAR-10 dataset and evaluate the model. | `pip install torch torchvision` | ❌ No | ✅ Yes |
| **9** | Perform Quantization on MobileNet V2 model using fbgemm quantization method in PyTorch framework and evaluate. | `pip install torch torchvision` *(already done)* | ❌ No | ✅ Yes |
| **10** | Perform L1 Structured Pruning on ResNet18 model using PyTorch framework and evaluate. | `pip install torch torchvision` *(already done)* | ❌ No | ✅ Yes |
