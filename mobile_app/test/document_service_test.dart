import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';
import 'package:smart_book_analyzer/models/book.dart';
import 'package:smart_book_analyzer/models/book_summary.dart';
import 'package:smart_book_analyzer/services/document_service.dart';

const sampleId = '1267a211-2cfe-4445-bfda-e4184f974fab';
const sample = SavedBook(id: sampleId, title: 'Doğa kitabı');

Map<String, Object> document() => {
  ...sample.toJson(),
  'ocr_profile': 'single_column_gray',
  'ocr_psm': 6,
  'pages': [
    {'page': 1, 'perspective_corrected': false},
    {'page': 2, 'perspective_corrected': true},
  ],
};

void main() {
  test(
    'multipart keeps repeated file fields and selected OCR profile',
    () async {
      final directory = await Directory.systemTemp.createTemp(
        'book_multipart_',
      );
      addTearDown(() => directory.delete(recursive: true));
      final first = await File(
        '${directory.path}/first.jpg',
      ).writeAsString('first-page');
      final second = await File(
        '${directory.path}/second.png',
      ).writeAsString('second-page');
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));
      final served = server.first.then((request) async {
        expect(request.method, 'POST');
        expect(request.uri.path, '/documents/upload');
        expect(request.headers.contentType?.mimeType, 'multipart/form-data');
        final body = await utf8.decoder.bind(request).join();
        expect(body, contains('\r\n\r\nDoğa kitabı'));
        expect(body, contains('name="ocr_profile"\r\n\r\nsingle_column_gray'));
        expect(RegExp('name="files"').allMatches(body).length, 2);
        expect(
          body.indexOf('second-page'),
          lessThan(body.indexOf('first-page')),
        );
        request.response
          ..statusCode = 201
          ..write(jsonEncode(document()));
        await request.response.close();
      });
      final service = DocumentService(
        baseAddress: 'http://127.0.0.1:${server.port}',
      );
      final result = await service.upload(sample.title, [
        XFile(second.path),
        XFile(first.path),
      ], OcrProfile.singleColumnGray);
      await served;
      expect(result.id, sampleId);
    },
  );

  test('document details report a missing book in Turkish', () async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    final served = server.first.then((request) async {
      expect(request.uri.path, '/documents/$sampleId');
      request.response.statusCode = 404;
      await request.response.close();
    });
    final service = DocumentService(
      baseAddress: 'http://127.0.0.1:${server.port}',
    );
    await expectLater(
      service.getDetails(sampleId),
      throwsA(
        isA<DocumentException>().having(
          (error) => error.message,
          'message',
          contains('bulunamadı'),
        ),
      ),
    );
    await served;
  });

  test(
    'sends a trimmed Turkish JSON question and parses the cited page',
    () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));
      final handled = server.first.then((request) async {
        expect(request.method, 'POST');
        expect(request.uri.path, '/documents/$sampleId/ask');
        expect(request.headers.contentType?.mimeType, 'application/json');
        expect(jsonDecode(await utf8.decoder.bind(request).join()), {
          'question': 'Arılar ne taşır?',
        });
        request.response.write(
          jsonEncode({
            'answer': 'Arılar polen taşır.',
            'citations': [
              {'source': 'Fen', 'page': 2, 'quote': 'Polen taşır.'},
            ],
          }),
        );
        await request.response.close();
      });
      final service = DocumentService(
        baseAddress: 'http://127.0.0.1:${server.port}',
      );
      final answer = await service.ask(sampleId, '  Arılar ne taşır? ');
      await handled;
      expect(answer.text, 'Arılar polen taşır.');
      expect(answer.citations.single.page, 2);
      await expectLater(
        service.ask(sampleId, '  '),
        throwsA(isA<DocumentException>()),
      );
    },
  );

  test('shows a Turkish timeout for a question request', () async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    server.listen((_) {});
    final service = DocumentService(
      baseAddress: 'http://127.0.0.1:${server.port}',
      questionTimeout: const Duration(milliseconds: 100),
    );
    await expectLater(
      service.ask(sampleId, 'Arılar ne taşır?'),
      throwsA(
        isA<DocumentException>().having(
          (error) => error.message,
          'message',
          contains('zamanında'),
        ),
      ),
    );
  });

  test(
    'listDocuments, deleteDocument, askWithStrategy and summarizeWithStrategy HTTP contracts',
    () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));

      server.listen((request) async {
        final path = request.uri.path;
        if (request.method == 'GET' && path == '/documents') {
          request.response.write(jsonEncode([sample.toJson()]));
        } else if (request.method == 'DELETE' && path == '/documents/$sampleId') {
          request.response.write(
            jsonEncode({'deleted': true, 'document_id': sampleId}),
          );
        } else if (request.method == 'POST' && path == '/documents/$sampleId/ask') {
          final body = jsonDecode(await utf8.decoder.bind(request).join());
          expect(body, {'question': 'Ne taşır?', 'strategy': 'grounded'});
          request.response.write(
            jsonEncode({
              'answer': 'Polen taşır.',
              'citations': [
                {
                  'source': 'Doğa kitabı',
                  'page': 1,
                  'quote': 'Arılar polen taşır.',
                },
              ],
            }),
          );
        } else if (request.method == 'POST' &&
            path == '/documents/$sampleId/summarize') {
          final body = jsonDecode(await utf8.decoder.bind(request).join());
          expect(body, {'mode': 'short', 'strategy': 'grounded'});
          request.response.write(
            jsonEncode({
              'title': 'Doğa kitabı',
              'mode': 'short',
              'strategy': 'grounded',
              'summary_text': 'Arılar polen taşır.',
              'fallback': false,
              'chapters': [
                {
                  'title': 'Bölüm 1',
                  'summary_text': 'Bölüm cümlesi.',
                  'summary_kind': 'source_sentences',
                  'excerpts': [
                    {
                      'source': 'Doğa kitabı',
                      'page': 1,
                      'text': 'Arılar polen taşır.',
                    },
                  ],
                },
              ],
              'excerpts': [
                {
                  'source': 'Doğa kitabı',
                  'page': 1,
                  'text': 'Arılar polen taşır.',
                },
              ],
            }),
          );
        }
        await request.response.close();
      });

      final service = DocumentService(
        baseAddress: 'http://127.0.0.1:${server.port}',
      );
      final listed = await service.listDocuments();
      expect(listed.single.id, sampleId);

      final ans = await service.askWithStrategy(
        sampleId,
        'Ne taşır?',
        grounded: true,
      );
      expect(ans.text, 'Polen taşır.');

      final sum = await service.summarizeWithStrategy(
        sampleId,
        SummaryMode.short,
        strategy: SummaryStrategy.grounded,
      );
      expect(sum.strategy, 'grounded');
      expect(sum.summaryText, 'Arılar polen taşır.');
      expect(sum.fallback, isFalse);
      expect(sum.chapters.single.summaryText, 'Bölüm cümlesi.');

      await service.deleteDocument(sampleId);
    },
  );

  if (const bool.fromEnvironment('VERIFY_LIVE_API')) {
    test(
      'uploads and reads a synthetic book on the real local FastAPI server',
      () async {
        final page = File(
          '../data/index/hierarchical_demo/layout/sentetik_sayfa_01.png',
        );
        expect(
          await page.exists(),
          isTrue,
          reason: 'Önce sentetik hiyerarşi demosunu çalıştırın.',
        );
        const service = DocumentService(baseAddress: 'http://127.0.0.1:8000');
        final saved = await service.upload('Flutter sentetik doğrulama', [
          XFile(page.path),
        ], OcrProfile.singleColumnGray);
        final details = await service.getDetails(saved.id);
        expect(details.book.id, saved.id);
        expect(details.profile, OcrProfile.singleColumnGray);
        expect(details.psm, 6);
        expect(details.pages.single.number, 1);
        final answer = await service.ask(saved.id, 'Arılar ne taşır?');
        expect(
          answer.citations.any(
            (citation) =>
                citation.page == 1 &&
                citation.quote.toLowerCase().contains('polen'),
          ),
          isTrue,
        );
        final missing = await service.ask(
          saved.id,
          'Bu kitaba göre İstanbul nüfusu kaçtır?',
        );
        expect(missing.citations, isEmpty);
        expect(missing.text, contains('yeterli bilgi yok'));
      },
      timeout: const Timeout(Duration(minutes: 6)),
    );
  }
}
