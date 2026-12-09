import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_book_analyzer/models/book_summary.dart';
import 'package:smart_book_analyzer/services/document_service.dart';

void main() {
  for (final mode in SummaryMode.values) {
    test('sends ${mode.name} and parses chapter and book excerpts', () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));
      final handled = server.first.then((request) async {
        expect(request.method, 'POST');
        expect(request.uri.path, '/documents/example/summarize');
        expect(request.headers.contentType?.mimeType, 'application/json');
        expect(jsonDecode(await utf8.decoder.bind(request).join()), {
          'mode': mode.name,
        });
        final excerpt = {
          'source': 'Doğa kitabı',
          'page': 2,
          'text': 'Çiçeklerde tozlaşma.',
        };
        request.response.write(
          jsonEncode({
            'title': 'Doğa kitabı',
            'mode': mode.name,
            'discarded_excerpts': 1,
            'chapters': [
              {
                'title': 'Çiçekler',
                'excerpts': [excerpt],
              },
            ],
            'excerpts': [excerpt],
          }),
        );
        await request.response.close();
      });
      final service = DocumentService(
        baseAddress: 'http://127.0.0.1:${server.port}',
      );
      final summary = await service.summarize('example', mode);
      await handled;
      expect(summary.mode, mode);
      expect(
        summary.chapters.single.excerpts.single.text,
        'Çiçeklerde tozlaşma.',
      );
      expect(summary.excerpts.single.page, 2);
      expect(summary.discardedExcerpts, 1);
    });
  }

  test('reports summary timeout in Turkish', () async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    server.listen((_) {});
    final service = DocumentService(
      baseAddress: 'http://127.0.0.1:${server.port}',
      summaryTimeout: const Duration(milliseconds: 100),
    );
    await expectLater(
      service.summarize('example', SummaryMode.short),
      throwsA(
        isA<DocumentException>().having(
          (error) => error.message,
          'message',
          contains('zamanında'),
        ),
      ),
    );
  });

  const id = String.fromEnvironment('SUMMARY_DOCUMENT_ID');
  if (id.isNotEmpty) {
    test(
      'shows chapter and book excerpts in both modes with real Ollama',
      () async {
        const service = DocumentService(baseAddress: 'http://127.0.0.1:8000');
        final details = await service.getDetails(id);
        expect(details.pages.length, 2);
        final short = await service.summarize(id, SummaryMode.short);
        final detailed = await service.summarize(id, SummaryMode.detailed);
        for (final summary in [short, detailed]) {
          expect(summary.chapters.length, 2);
          expect(summary.excerpts.map((excerpt) => excerpt.page).toSet(), {
            1,
            2,
          });
          expect(
            summary.excerpts.every(
              (excerpt) => excerpt.source == details.book.title,
            ),
            isTrue,
          );
          for (final chapter in summary.chapters) {
            expect(chapter.excerpts, isNotEmpty);
          }
        }
        expect(detailed.excerpts.length, greaterThan(short.excerpts.length));
      },
      timeout: const Timeout(Duration(minutes: 11)),
    );
  }
}
