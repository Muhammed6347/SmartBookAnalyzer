import 'package:flutter/foundation.dart';
import 'package:image_picker/image_picker.dart';

class PagePicker {
  const PagePicker();

  Future<List<XFile>> pick({required bool camera, required int limit}) async {
    final picker = ImagePicker();
    if (camera) {
      final photo = await picker.pickImage(source: ImageSource.camera);
      return photo == null ? [] : [photo];
    }
    if (limit == 1) {
      final photo = await picker.pickImage(source: ImageSource.gallery);
      return photo == null ? [] : [photo];
    }
    return picker.pickMultiImage(limit: limit);
  }

  /// Recovers camera or gallery files if Android recreated the activity.
  Future<List<XFile>> recover() async {
    if (defaultTargetPlatform != TargetPlatform.android) return [];
    final response = await ImagePicker().retrieveLostData();
    if (response.exception case final error?) throw error;
    return response.files ?? [];
  }
}
