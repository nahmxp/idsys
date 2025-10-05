// lib/main.dart
import 'dart:io';
import 'dart:ui' as ui;
import 'dart:typed_data';
import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
// removed tflite_flutter_helper dependency to keep this file self-contained
import 'dart:math';

void main() {
  runApp(MyApp());
}

class Detection {
  final Rect rect;
  final String label;
  final double score;
  final ui.Image? maskImage;
  final Color color;
  Detection({
    required this.rect,
    required this.label,
    required this.score,
    this.maskImage,
    this.color = Colors.red,
  });
}

class MyApp extends StatefulWidget {
  @override
  State<MyApp> createState() => _MyAppState();
}

class _MyAppState extends State<MyApp> {
  Interpreter? _interpreter;
  List<String> _labels = [];
  File? _imageFile;
  ui.Image? _uiImage;
  List<Detection> _detections = [];
  String _modelSelected = 'FP32';
  bool _busy = false;

  final int inputSize = 640; // use same size you trained / exported with

  @override
  void initState() {
    super.initState();
    _loadLabels();
    _loadModel(); // load default FP32
  }

  // Draw detections onto the provided ui.Image and return a new ui.Image with annotations.
  Future<ui.Image> _renderAnnotatedImage(
    ui.Image src,
    List<Detection> dets,
  ) async {
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    final paint = Paint();
    // draw original image
    canvas.drawImage(src, Offset.zero, paint);

    // draw boxes and labels
    final boxPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4.0
      ..color = Colors.red;
    final fillPaint = Paint()
      ..style = PaintingStyle.fill
      ..color = Colors.red.withOpacity(0.4);

    final textPainter = TextPainter(textDirection: TextDirection.ltr);

    for (var d in dets) {
      // box
      canvas.drawRect(d.rect, boxPaint);
      // center point
      final cx = d.rect.center.dx;
      final cy = d.rect.center.dy;
      canvas.drawCircle(Offset(cx, cy), 6.0, fillPaint);

      // label
      final textSpan = TextSpan(
        text: '${d.label} ${(d.score * 100).toStringAsFixed(0)}%',
        style: TextStyle(
          color: Colors.white,
          fontSize: 20,
          backgroundColor: Colors.black54,
        ),
      );
      textPainter.text = textSpan;
      textPainter.layout();
      textPainter.paint(
        canvas,
        Offset(d.rect.left, max(0.0, d.rect.top - textPainter.height - 4.0)),
      );
    }

    final picture = recorder.endRecording();
    final img = await picture.toImage(src.width, src.height);
    return img;
  }

  Future<void> _loadLabels() async {
    final labelsData = await rootBundle.loadString('assets/models/labels.txt');
    setState(() {
      _labels = labelsData
          .split('\n')
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty)
          .toList();
    });
  }

  Future<void> _loadModel() async {
    setState(() {
      _busy = true;
      _detections = [];
    });
    try {
      // choose model by _modelSelected
      final modelPath = _modelSelected == 'FP16'
          ? 'assets/models/best_float16.tflite'
          : 'assets/models/best_float32.tflite';

      // Close previous interpreter if exists
      _interpreter?.close();

      // Load model bytes directly from assets and create interpreter from buffer
      final data = await rootBundle.load(modelPath);
      final bytes = data.buffer.asUint8List();
      _interpreter = await Interpreter.fromBuffer(
        bytes,
        options: InterpreterOptions()..threads = 4,
      );

      print(
        'Interpreter loaded. Input tensors: ${_interpreter!.getInputTensors().length}, output tensors: ${_interpreter!.getOutputTensors().length}',
      );
      // ensure tensors allocated
      try {
        _interpreter!.allocateTensors();
        print('Interpreter allocateTensors OK');
      } catch (e) {
        print('allocateTensors failed: $e');
      }
      // print input tensor shapes for debugging
      for (var it in _interpreter!.getInputTensors()) {
        print(
          'Input tensor: name=${it.name}, shape=${it.shape}, type=${it.type}',
        );
      }
      // debug: print tensor shapes
      for (var t in _interpreter!.getOutputTensors()) {
        print(
          'Output tensor: name=${t.name}, shape=${t.shape}, type=${t.type}',
        );
      }
    } catch (e, st) {
      print('Error loading model: $e\n$st');
    } finally {
      setState(() {
        _busy = false;
      });
    }
  }

  Future<void> _pickImage() async {
    final picker = ImagePicker();
    final XFile? picked = await picker.pickImage(source: ImageSource.gallery);
    if (picked == null) return;
    setState(() {
      _imageFile = File(picked.path);
      _uiImage = null;
      _detections = [];
    });
    await _loadUiImage();
  }

  Future<void> _loadUiImage() async {
    if (_imageFile == null) return;
    final data = await _imageFile!.readAsBytes();
    final codec = await ui.instantiateImageCodec(data);
    final frame = await codec.getNextFrame();
    setState(() {
      _uiImage = frame.image;
    });
  }

  /// Run inference pipeline
  Future<void> _runInference() async {
    if (_interpreter == null || _imageFile == null) {
      ScaffoldMessenger.maybeOf(
        context,
      )?.showSnackBar(SnackBar(content: Text('Model or image not loaded')));
      return;
    }

    setState(() {
      _busy = true;
      _detections = [];
    });

    // 1. Load image bytes and create ui.Image
    final bytes = await _imageFile!.readAsBytes();
    final ui.Image uiImg = await decodeImageFromList(bytes);
    final origW = uiImg.width.toDouble();
    final origH = uiImg.height.toDouble();

    // 2. Resize image to model inputSize using a Canvas (keeps UI-only logic)
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    final paint = Paint();
    final src = Rect.fromLTWH(0, 0, origW, origH);
    final dst = Rect.fromLTWH(0, 0, inputSize.toDouble(), inputSize.toDouble());
    canvas.drawImageRect(uiImg, src, dst, paint);
    final picture = recorder.endRecording();
    final ui.Image resized = await picture.toImage(inputSize, inputSize);

    // 3. Extract RGBA bytes from resized image
    final byteData = await resized.toByteData(
      format: ui.ImageByteFormat.rawRgba,
    );
    if (byteData == null) {
      print('Failed to get image bytes from resized image');
      setState(() {
        _busy = false;
      });
      return;
    }
    final Uint8List rgbaBytes = byteData.buffer.asUint8List();

    // 4. Convert RGBA (bytes) to normalized Float32List in NHWC (ignoring alpha)
    final int width = inputSize;
    final int height = inputSize;
    final int channels = 3;
    final Float32List nhwcList = Float32List(1 * width * height * channels);
    int outIndex = 0;
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final int idx = (y * width + x) * 4; // RGBA
        final int r = rgbaBytes[idx];
        final int g = rgbaBytes[idx + 1];
        final int b = rgbaBytes[idx + 2];
        // normalize to 0..1
        nhwcList[outIndex++] = r / 255.0;
        nhwcList[outIndex++] = g / 255.0;
        nhwcList[outIndex++] = b / 255.0;
      }
    }

    // Detect model input layout (NHWC vs NCHW) and create inputList accordingly
    final inputTensor = _interpreter!.getInputTensors()[0];
    final inShape = inputTensor.shape; // expected layout
    final inputType = inputTensor.type;
    print('Input tensor type: $inputType shape: $inShape');
    // Always build NHWC float array first (normalized) and raw uint8 array as fallback
    // nhwcList already contains normalized floats (0..1)
    // build a Uint8List version as well
    final Uint8List nhwcUint8 = Uint8List(width * height * 3);
    int uiIdx = 0;
    for (int i = 0; i < width * height; i++) {
      final int r = (nhwcList[i * 3 + 0] * 255).round();
      final int g = (nhwcList[i * 3 + 1] * 255).round();
      final int b = (nhwcList[i * 3 + 2] * 255).round();
      nhwcUint8[uiIdx++] = r;
      nhwcUint8[uiIdx++] = g;
      nhwcUint8[uiIdx++] = b;
    }

    Float32List floatInputList;
    // Handle layout
    if (inShape.length == 4 && inShape[1] == 3) {
      // Model expects NCHW: [1,3,H,W]
      final int b = inShape[0];
      final int c = inShape[1];
      final int h = inShape[2];
      final int w = inShape[3];
      print('Model expects NCHW input: $inShape');
      floatInputList = Float32List(b * c * h * w);
      // nhwcList is [H,W,3]; we need to reorder to [C,H,W]
      for (int by = 0; by < b; by++) {
        for (int ci = 0; ci < c; ci++) {
          for (int yy = 0; yy < h; yy++) {
            for (int xx = 0; xx < w; xx++) {
              final int nhwcIndex =
                  ((yy * w) + xx) * 3 + ci; // channel ci at NHWC
              final int destIndex =
                  by * (c * h * w) + ci * (h * w) + yy * w + xx;
              floatInputList[destIndex] = nhwcList[nhwcIndex];
            }
          }
        }
      }
    } else if (inShape.length == 4 && inShape[3] == 3) {
      // Model expects NHWC: [1,H,W,3]
      print('Model expects NHWC input: $inShape');
      floatInputList = nhwcList;
    } else {
      // Unexpected layout: fall back to NHWC sized to inputSize
      print('Unexpected input tensor shape $inShape, falling back to NHWC');
      floatInputList = nhwcList;
    }

    // Choose run input type according to interpreter input type
    Object runInput;
    final String tname = inputType.toString().toLowerCase();
    if (tname.contains('uint8')) {
      runInput = nhwcUint8;
      print('Using uint8 inputs');
    } else {
      runInput = floatInputList;
      print('Using float32 inputs');
    }

    // Prepare output buffer(s). Since output shapes vary, we request output tensor info and allocate dynamic buffers.
    final outputTensors = _interpreter!.getOutputTensors();

    // Use a map to receive outputs keyed by ordinal index (0..n-1)
    // Use a map to receive outputs keyed by ordinal index (0..n-1)
    Map<int, Object> outputs = {};

    // Helper: create nested lists matching a tensor shape
    Object _createNestedList(List<int> shape) {
      if (shape.isEmpty) return 0.0;
      final int dim0 = shape[0];
      final sub = shape.sublist(1);
      return List.generate(dim0, (_) => _createNestedList(sub));
    }

    // Helper: flatten nested numeric lists into a flat List<double>
    List<double> _flattenNestedList(Object nested) {
      final out = <double>[];
      void rec(obj) {
        if (obj is double)
          out.add(obj);
        else if (obj is int)
          out.add(obj.toDouble());
        else if (obj is List)
          for (var e in obj) rec(e);
        else if (obj is Float32List)
          for (var v in obj) out.add(v.toDouble());
        else if (obj is List<double>)
          out.addAll(obj);
      }

      rec(nested);
      return out;
    }

    // allocate nested outputs for each tensor by ordinal
    for (int i = 0; i < outputTensors.length; i++) {
      final tensor = outputTensors[i];
      final shape = tensor.shape;
      outputs[i] = _createNestedList(shape);
    }

    // Run inference
    bool ran = false;
    // Build nested input (List) matching [1,H,W,3]
    final nestedInput = List.generate(1, (_) {
      return List.generate(height, (y) {
        return List.generate(width, (x) {
          final int idx = (y * width + x) * 3;
          return [nhwcList[idx], nhwcList[idx + 1], nhwcList[idx + 2]];
        });
      });
    });

    // Attempt A: nested input + nested outputs (preferred)
    try {
      print('Attempt A: nested input + nested outputs');
      _interpreter!.runForMultipleInputs([nestedInput], outputs);
      ran = true;
    } catch (e, st) {
      print('Attempt A failed: $e\n$st');
    }

    // Attempt B: typed flat input + nested outputs
    if (!ran) {
      try {
        print('Attempt B: flat Typed input (Float32List) + nested outputs');
        _interpreter!.runForMultipleInputs([runInput], outputs);
        ran = true;
      } catch (e, st) {
        print('Attempt B failed: $e\n$st');
      }
    }

    // Attempt C: flat Typed input + flat outputs (fallback)
    if (!ran) {
      try {
        print('Attempt C: flat Typed input + flat outputs (fallback)');
        var flatOut = <int, Object>{};
        for (int i = 0; i < outputTensors.length; i++) {
          final shape = outputTensors[i].shape;
          flatOut[i] = Float32List(shape.reduce((a, b) => a * b));
        }
        _interpreter!.runForMultipleInputs([runInput], flatOut);
        outputs = flatOut;
        ran = true;
      } catch (e, st) {
        print('Attempt C failed: $e\n$st');
      }
    }

    if (!ran) {
      print('All run attempts failed');
      setState(() {
        _busy = false;
      });
      return;
    }

    // Debug: print shapes & first elements
    // Print outputs in the same order as outputTensors
    // Normalize outputs: if nested, flatten into Float32List for decoding
    for (int i = 0; i < outputTensors.length; i++) {
      final tensor = outputTensors[i];
      final obj = outputs[i]!;
      Float32List f;
      if (obj is Float32List) {
        f = obj;
      } else {
        final flat = _flattenNestedList(obj);
        f = Float32List.fromList(flat);
        outputs[i] = f;
      }
      print(
        'Output tensor ordinal=$i length=${f.length} first10=${f.take(10).toList()}',
      );
      print('Tensor shape: ${tensor.shape}');
    }

    // 4. Decode outputs to bounding boxes (this part handles common layouts)
    // We'll attempt to parse common YOLO TFLite detection layout:
    // - If an output size corresponds to [1, N, 6] or [1, N, 7] etc, we reshape and parse rows.
    List<Detection> detections = [];

    for (int oi = 0; oi < outputTensors.length; oi++) {
      final tensorInfo = outputTensors[oi];
      final shape =
          tensorInfo.shape; // e.g. [1, 8400, 6] or [1, 37, 8400] (rare)
      final flat = outputs[oi] as Float32List;
      if (shape.length == 3 && shape[0] == 1) {
        final rows = shape[1];
        final cols = shape[2];
        // reshape and parse rows
        for (int r = 0; r < rows; r++) {
          final base = r * cols;
          // heuristic: many YOLO tflite row formats include [x, y, w, h, conf, cls, ...] or [cx,cy,w,h,score,cls]
          if (cols >= 6) {
            double x = flat[base + 0];
            double y = flat[base + 1];
            double w = flat[base + 2];
            double h = flat[base + 3];
            double score = flat[base + 4];
            double classId = flat[base + 5];
            if (score > 0.3) {
              // threshold - tune as needed
              // Coordinates might be center-based or corner-based depending on export.
              // We'll assume x,y,w,h are center and width/height in pixels relative to input size.
              double cx = x;
              double cy = y;
              double bw = w;
              double bh = h;
              // If values appear in 0..1 range, scale to image
              if (cx <= 1.0 && cy <= 1.0 && bw <= 1.0 && bh <= 1.0) {
                cx *= inputSize;
                cy *= inputSize;
                bw *= inputSize;
                bh *= inputSize;
              }
              final left = (cx - bw / 2).clamp(0.0, inputSize.toDouble());
              final top = (cy - bh / 2).clamp(0.0, inputSize.toDouble());
              final right = (cx + bw / 2).clamp(0.0, inputSize.toDouble());
              final bottom = (cy + bh / 2).clamp(0.0, inputSize.toDouble());
              // Map box from inputSize to original image size
              final origW = _uiImage!.width.toDouble();
              final origH = _uiImage!.height.toDouble();
              final scaleX = origW / inputSize;
              final scaleY = origH / inputSize;
              final rect = Rect.fromLTRB(
                left * scaleX,
                top * scaleY,
                right * scaleX,
                bottom * scaleY,
              );
              final label =
                  (classId.round() >= 0 && classId.round() < _labels.length)
                  ? _labels[classId.round()]
                  : '${classId.toInt()}';
              detections.add(Detection(rect: rect, label: label, score: score));
            }
          }
        }
      } else {
        // other shapes (print already displayed) - skip here
      }
    }

    // 5. Perform NMS (simple IoU-based)
    final finalDetections = _nonMaxSuppression(detections, iouThreshold: 0.45);

    // Render annotated image (draw boxes, labels, and center points) and replace displayed image
    try {
      if (_uiImage != null) {
        final annotated = await _renderAnnotatedImage(
          _uiImage!,
          finalDetections,
        );
        setState(() {
          _uiImage = annotated;
          _detections = finalDetections; // keep detections if you want
          _busy = false;
        });
      } else {
        setState(() {
          _detections = finalDetections;
          _busy = false;
        });
      }
    } catch (e, st) {
      print('Failed to render annotated image: $e\n$st');
      setState(() {
        _detections = finalDetections;
        _busy = false;
      });
    }
  }

  /// Basic IoU
  double _iou(Rect a, Rect b) {
    final intersection = a.intersect(b);
    if (intersection.isEmpty) return 0.0;
    final interArea = intersection.width * intersection.height;
    final unionArea = a.width * a.height + b.width * b.height - interArea;
    return interArea / unionArea;
  }

  /// Very simple NMS - keep boxes by score
  List<Detection> _nonMaxSuppression(
    List<Detection> dets, {
    double iouThreshold = 0.45,
  }) {
    final out = <Detection>[];
    dets.sort((a, b) => b.score.compareTo(a.score));
    final taken = List<bool>.filled(dets.length, false);
    for (int i = 0; i < dets.length; i++) {
      if (taken[i]) continue;
      out.add(dets[i]);
      for (int j = i + 1; j < dets.length; j++) {
        if (!taken[j]) {
          if (dets[i].label == dets[j].label &&
              _iou(dets[i].rect, dets[j].rect) > iouThreshold) {
            taken[j] = true;
          }
        }
      }
    }
    return out;
  }

  @override
  Widget build(BuildContext context) {
    // we need to ensure labels are loaded before showing buttons
    return MaterialApp(
      home: Scaffold(
        appBar: AppBar(title: Text('YOLO TFLite Demo')),
        body: Column(
          children: [
            Wrap(
              spacing: 12,
              runSpacing: 8,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                SizedBox(width: 12),
                Text('Model:'),
                SizedBox(width: 8),
                DropdownButton<String>(
                  value: _modelSelected,
                  items: ['FP32', 'FP16']
                      .map((m) => DropdownMenuItem(value: m, child: Text(m)))
                      .toList(),
                  onChanged: (s) async {
                    if (s == null) return;
                    setState(() {
                      _modelSelected = s;
                    });
                    await _loadModel();
                  },
                ),
                ElevatedButton.icon(
                  icon: Icon(Icons.image),
                  label: Text('Pick Image'),
                  onPressed: _busy ? null : _pickImage,
                ),
                ElevatedButton.icon(
                  icon: Icon(Icons.play_arrow),
                  label: Text('Analyze'),
                  onPressed: (_busy || _imageFile == null)
                      ? null
                      : _runInference,
                ),
                ElevatedButton(
                  child: Text('Test Model'),
                  onPressed: _busy ? null : _testModelRun,
                ),
              ],
            ),
            SizedBox(height: 8),
            Expanded(
              child: _uiImage == null
                  ? Center(child: Text('Pick an image to analyze'))
                  : FittedBox(
                      fit: BoxFit.contain,
                      child: SizedBox(
                        width: _uiImage!.width.toDouble(),
                        height: _uiImage!.height.toDouble(),
                        child: CustomPaint(
                          painter: ImagePainter(
                            image: _uiImage!,
                            detections: _detections,
                          ),
                        ),
                      ),
                    ),
            ),
            if (_busy) LinearProgressIndicator(),
            SizedBox(height: 8),
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  /// Debug method: run the interpreter with a zero-filled nested input matching the model input shape
  Future<void> _testModelRun() async {
    if (_interpreter == null) {
      print('Interpreter not loaded');
      return;
    }
    setState(() {
      _busy = true;
    });
    try {
      final inputTensor = _interpreter!.getInputTensors()[0];
      final shape = inputTensor.shape; // e.g. [1, H, W, C]
      print('Test run using input shape $shape and type ${inputTensor.type}');
      if (shape.length == 4) {
        final int b = shape[0];
        final int h = shape[1];
        final int w = shape[2];
        final int c = shape[3];
        final nested = List.generate(
          b,
          (_) => List.generate(
            h,
            (_) => List.generate(w, (_) => List<double>.filled(c, 0.0)),
          ),
        );
        final outMap = <int, Object>{};
        for (int i = 0; i < _interpreter!.getOutputTensors().length; i++) {
          final s = _interpreter!.getOutputTensors()[i].shape;
          final n = s.reduce((a, b) => a * b);
          outMap[i] = Float32List(n);
        }
        _interpreter!.runForMultipleInputs([nested], outMap);
        outMap.forEach((k, v) {
          final f = v as Float32List;
          print(
            'Test output $k len=${f.length} first10=${f.take(10).toList()}',
          );
        });
      } else {
        print('Unsupported input rank for test run: ${shape.length}');
      }
    } catch (e, st) {
      print('Test run failed: $e\n$st');
    } finally {
      setState(() {
        _busy = false;
      });
    }
  }
}

class ImagePainter extends CustomPainter {
  final ui.Image image;
  final List<Detection> detections;
  ImagePainter({required this.image, required this.detections});

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    canvas.drawImage(image, Offset.zero, paint);

    // overlay boxes
    final boxPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0
      ..color = Colors.red;
    final textPainter = TextPainter(textDirection: TextDirection.ltr);

    for (var d in detections) {
      canvas.drawRect(d.rect, boxPaint);
      final textSpan = TextSpan(
        text: '${d.label} ${(d.score * 100).toStringAsFixed(0)}%',
        style: TextStyle(
          color: Colors.red,
          fontSize: 18,
          backgroundColor: Colors.white70,
        ),
      );
      textPainter.text = textSpan;
      textPainter.layout();
      textPainter.paint(
        canvas,
        Offset(d.rect.left, max(0.0, d.rect.top - textPainter.height)),
      );
    }
  }

  @override
  bool shouldRepaint(covariant ImagePainter oldDelegate) {
    return oldDelegate.detections != detections || oldDelegate.image != image;
  }
}
