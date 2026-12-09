import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

import '../models/book.dart';

class BookStore {
  const BookStore();

  static const _key = 'uploaded_books_v1';

  /// Loads only the titles and UUIDs saved on this device.
  Future<List<SavedBook>> load() async {
    final prefs = await SharedPreferences.getInstance();
    final stored = prefs.getString(_key);
    if (stored == null) return [];
    final values = jsonDecode(stored);
    if (values is! List) throw const FormatException('Invalid library');
    return values.map((item) {
      if (item is! Map<String, dynamic>) {
        throw const FormatException('Invalid book');
      }
      return SavedBook.fromJson(item);
    }).toList();
  }

  /// Upserts the uploaded UUID and returns the library after it is saved.
  Future<List<SavedBook>> save(SavedBook book) async {
    final books = await load();
    books.removeWhere((item) => item.id == book.id);
    books.insert(0, book);
    final prefs = await SharedPreferences.getInstance();
    if (!await prefs.setString(
      _key,
      jsonEncode(books.map((item) => item.toJson()).toList()),
    )) {
      throw StateError('Could not save book');
    }
    return books;
  }

  /// Removes a deleted book UUID from the local device list.
  Future<List<SavedBook>> remove(String id) async {
    final books = await load();
    books.removeWhere((item) => item.id == id);
    final prefs = await SharedPreferences.getInstance();
    if (!await prefs.setString(
      _key,
      jsonEncode(books.map((item) => item.toJson()).toList()),
    )) {
      throw StateError('Could not save library');
    }
    return books;
  }

  /// Replaces the local cache with the authoritative server document list.
  Future<List<SavedBook>> replaceAll(List<SavedBook> serverBooks) async {
    final seen = <String>{};
    final unique = <SavedBook>[];
    for (final book in serverBooks) {
      if (seen.add(book.id)) {
        unique.add(book);
      }
    }
    final prefs = await SharedPreferences.getInstance();
    if (!await prefs.setString(
      _key,
      jsonEncode(unique.map((item) => item.toJson()).toList()),
    )) {
      throw StateError('Could not save library');
    }
    return unique;
  }
}
