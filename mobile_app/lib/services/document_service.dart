import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

import '../models/book.dart';
import '../models/book_answer.dart';
import '../models/book_summary.dart';

class DocumentException implements Exception {
  const DocumentException(this.message);
  final String message;
}

class DocumentService {
  const DocumentService({
    this.baseAddress = 'http://10.0.2.2:8000',
    this.uploadTimeout = const Duration(minutes: 5),
    this.detailTimeout = const Duration(seconds: 10),
    this.questionTimeout = const Duration(minutes: 5),
    this.summaryTimeout = const Duration(minutes: 5),
  });

  static const maxQuestionLength = 1000;
  static const maxPages = 10;
  static const maxPageBytes = 8 * 1024 * 1024;
  static const maxRequestBytes = 32 * 1024 * 1024;

  final String baseAddress;
  final Duration uploadTimeout;
  final Duration detailTimeout;
  final Duration questionTimeout;
  final Duration summaryTimeout;

  /// Sends the pages as repeated multipart fields in their displayed order.
  Future<SavedBook> upload(
    String title,
    List<XFile> pages,
    OcrProfile profile,
  ) async {
    _checkDebug();
    if (title.trim().isEmpty ||
        title.trim().runes.length > 200 ||
        pages.isEmpty ||
        pages.length > maxPages) {
      throw const DocumentException('Kitap adı ve 1–10 sayfa gereklidir.');
    }

    try {
      final request = http.MultipartRequest('POST', _uri('/documents/upload'))
        ..followRedirects = false
        ..fields['title'] = title.trim()
        ..fields['ocr_profile'] = profile.value;
      for (final page in pages) {
        if (await page.length() > maxPageBytes) {
          throw const DocumentException('Her sayfa en çok 8 MiB olabilir.');
        }
        request.files.add(
          await http.MultipartFile.fromPath('files', page.path),
        );
      }
      if (request.contentLength > maxRequestBytes) {
        throw const DocumentException(
          'Yükleme toplamda en çok 32 MiB olabilir.',
        );
      }
      return _send(request, 201, uploadTimeout, SavedBook.fromJson);
    } on FileSystemException {
      throw const DocumentException(
        'Seçilen sayfalardan biri okunamadı. Fotoğrafı yeniden seçin.',
      );
    }
  }

  /// Lists documents currently stored on the backend server.
  Future<List<SavedBook>> listDocuments() async {
    _checkDebug();
    final request = http.Request('GET', _uri('/documents'))
      ..followRedirects = false;
    return _sendDynamic(request, 200, detailTimeout, (body) {
      if (body is! List) {
        throw const FormatException('Expected document list');
      }
      return List.unmodifiable(
        body.map((item) {
          if (item is! Map<String, dynamic>) {
            throw const FormatException('Invalid document item');
          }
          return SavedBook.fromJson(item);
        }),
      );
    });
  }

  /// Deletes a document and its vector index on the backend server.
  Future<void> deleteDocument(String id) async {
    _checkDebug();
    final request = http.Request(
      'DELETE',
      _uri('/documents/${Uri.encodeComponent(id)}'),
    )..followRedirects = false;
    await _send(request, 200, detailTimeout, (body) => body);
  }

  Future<BookDetails> getDetails(String id) async {
    _checkDebug();
    final request = http.Request(
      'GET',
      _uri('/documents/${Uri.encodeComponent(id)}'),
    )..followRedirects = false;
    final details = await _send(
      request,
      200,
      detailTimeout,
      BookDetails.fromJson,
    );
    if (details.book.id != id) {
      throw const DocumentException('Sunucu farklı bir kitap kaydı döndürdü.');
    }
    return details;
  }

  /// Sends a Turkish question for the selected document.
  Future<BookAnswer> ask(String id, String question) async {
    _checkDebug();
    question = question.trim();
    if (question.isEmpty || question.runes.length > maxQuestionLength) {
      throw const DocumentException('Soru 1–1000 karakter arasında olmalıdır.');
    }
    final request =
        http.Request('POST', _uri('/documents/${Uri.encodeComponent(id)}/ask'))
          ..followRedirects = false
          ..headers['Content-Type'] = 'application/json; charset=utf-8'
          ..bodyBytes = utf8.encode(jsonEncode({'question': question}));
    return _send(request, 200, questionTimeout, BookAnswer.fromJson);
  }

  /// Sends a Turkish question with optional grounded natural synthesis.
  Future<BookAnswer> askWithStrategy(
    String id,
    String question, {
    bool grounded = false,
  }) async {
    if (!grounded) {
      return ask(id, question);
    }
    _checkDebug();
    question = question.trim();
    if (question.isEmpty || question.runes.length > maxQuestionLength) {
      throw const DocumentException('Soru 1–1000 karakter arasında olmalıdır.');
    }
    final request =
        http.Request('POST', _uri('/documents/${Uri.encodeComponent(id)}/ask'))
          ..followRedirects = false
          ..headers['Content-Type'] = 'application/json; charset=utf-8'
          ..bodyBytes = utf8.encode(
            jsonEncode({'question': question, 'strategy': 'grounded'}),
          );
    return _send(request, 200, questionTimeout, BookAnswer.fromJson);
  }

  /// Requests a source-backed summary for an existing document.
  Future<BookSummary> summarize(String id, SummaryMode mode) async {
    _checkDebug();
    final request =
        http.Request(
            'POST',
            _uri('/documents/${Uri.encodeComponent(id)}/summarize'),
          )
          ..followRedirects = false
          ..headers['Content-Type'] = 'application/json; charset=utf-8'
          ..bodyBytes = utf8.encode(jsonEncode({'mode': mode.name}));
    final summary = await _send(
      request,
      200,
      summaryTimeout,
      BookSummary.fromJson,
    );
    if (summary.mode != mode) {
      throw const DocumentException('Sunucu farklı bir özet türü döndürdü.');
    }
    return summary;
  }

  /// Requests a summary with explicit strategy selection.
  Future<BookSummary> summarizeWithStrategy(
    String id,
    SummaryMode mode, {
    SummaryStrategy strategy = SummaryStrategy.extractive,
  }) async {
    if (strategy == SummaryStrategy.extractive) {
      return summarize(id, mode);
    }
    _checkDebug();
    final request =
        http.Request(
            'POST',
            _uri('/documents/${Uri.encodeComponent(id)}/summarize'),
          )
          ..followRedirects = false
          ..headers['Content-Type'] = 'application/json; charset=utf-8'
          ..bodyBytes = utf8.encode(
            jsonEncode({'mode': mode.name, 'strategy': 'grounded'}),
          );
    final summary = await _send(
      request,
      200,
      summaryTimeout,
      BookSummary.fromJson,
    );
    if (summary.mode != mode) {
      throw const DocumentException('Sunucu farklı bir özet türü döndürmedi.');
    }
    return summary;
  }

  Uri _uri(String path) => Uri.parse(baseAddress).resolve(path);

  void _checkDebug() {
    if (!kDebugMode) {
      throw const DocumentException(
        'Yerel sunucu bağlantısı yalnızca debug sürümünde kullanılabilir.',
      );
    }
  }

  Future<T> _send<T>(
    http.BaseRequest request,
    int expected,
    Duration timeout,
    T Function(Map<String, dynamic>) decode,
  ) => _sendDynamic(request, expected, timeout, (body) {
    if (body is! Map<String, dynamic>) {
      throw const FormatException('Expected object');
    }
    return decode(body);
  });

  Future<T> _sendDynamic<T>(
    http.BaseRequest request,
    int expected,
    Duration timeout,
    T Function(Object?) decode,
  ) async {
    final client = http.Client();
    try {
      request.headers['Accept'] = 'application/json';
      final response = await client
          .send(request)
          .then(http.Response.fromStream)
          .timeout(timeout);
      if (response.statusCode != expected) {
        Object? detail;
        try {
          final body = jsonDecode(utf8.decode(response.bodyBytes));
          if (body is Map<String, dynamic>) detail = body['detail'];
        } on FormatException {
          // Use the status-code message when the error body is unavailable.
        }
        final message = switch (response.statusCode) {
          404 => 'Kitap sunucuda bulunamadı.',
          413 => 'Sayfa veya toplam yükleme boyutu sınırı aşıldı.',
          415 => 'Yalnızca JPG ve PNG fotoğrafları yüklenebilir.',
          422 when detail is String && detail.trim().isNotEmpty => detail,
          422 when request is http.MultipartRequest =>
            'Kitap bilgilerini ve sayfa fotoğraflarını kontrol edin.',
          422 => 'Gönderilen bilgileri kontrol edin.',
          502 =>
            'Yanıt modeli kullanılamıyor. Ollama bağlantısını kontrol edin.',
          504 => 'Yanıt modeli zamanında cevap vermedi. Tekrar deneyin.',
          503 => 'Sunucu şu anda kitap işleyemiyor. Daha sonra tekrar deneyin.',
          _ => 'Sunucu isteği tamamlayamadı (HTTP ${response.statusCode}).',
        };
        throw DocumentException(message);
      }
      final body = jsonDecode(utf8.decode(response.bodyBytes));
      return decode(body);
    } on TimeoutException {
      throw DocumentException(
        request is http.MultipartRequest
            ? 'Yükleme yanıtı zamanında alınamadı. Sunucuda işlem tamamlanmış olabilir.'
            : 'Sunucudan zamanında yanıt alınamadı.',
      );
    } on FileSystemException {
      throw const DocumentException(
        'Seçilen fotoğraf okunamadı. Yeniden seçin.',
      );
    } on SocketException {
      throw const DocumentException(
        'Sunucuya ulaşılamadı. FastAPI bağlantısını kontrol edin.',
      );
    } on http.ClientException {
      throw const DocumentException(
        'Sunucuyla bağlantı kurulamadı veya bağlantı kesildi.',
      );
    } on FormatException {
      throw const DocumentException(
        'Sunucu beklenen yanıt biçimini döndürmedi.',
      );
    } finally {
      client.close();
    }
  }
}
