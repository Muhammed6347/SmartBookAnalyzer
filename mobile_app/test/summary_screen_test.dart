import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:smart_book_analyzer/models/book.dart';
import 'package:smart_book_analyzer/models/book_summary.dart';
import 'package:smart_book_analyzer/screens/summary_screen.dart';
import 'package:smart_book_analyzer/services/document_service.dart';

class _Summaries extends DocumentService {
  final calls = <(String, SummaryMode)>[];
  Completer<BookSummary> result = Completer<BookSummary>();

  @override
  Future<BookSummary> summarize(String id, SummaryMode mode) {
    calls.add((id, mode));
    return result.future;
  }

  @override
  Future<BookSummary> summarizeWithStrategy(
    String id,
    SummaryMode mode, {
    SummaryStrategy strategy = SummaryStrategy.extractive,
  }) => summarize(id, mode);
}

void main() {
  testWidgets(
    'chooses mode, blocks duplicate requests and displays both source lists',
    (tester) async {
      final service = _Summaries();
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SummaryScreen(
              books: Future.value(const [
                SavedBook(id: 'book-2', title: 'Fen kitabı'),
              ]),
              service: service,
              onAddBook: () {},
              onReloadBooks: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      final button = find.widgetWithText(FilledButton, 'Özet oluştur');
      expect(tester.widget<FilledButton>(button).onPressed, isNull);
      await tester.tap(find.byIcon(Icons.arrow_drop_down));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Fen kitabı').last);
      await tester.pumpAndSettle();
      await tester.tap(find.text('Ayrıntılı'));
      await tester.pumpAndSettle();
      final action = tester.widget<FilledButton>(button).onPressed!;
      action();
      action();
      await tester.pump();
      expect(service.calls, [('book-2', SummaryMode.detailed)]);
      expect(tester.widget<FilledButton>(button).onPressed, isNull);
      expect(find.byType(LinearProgressIndicator), findsOneWidget);

      service.result.complete(
        const BookSummary(
          'Fen kitabı',
          SummaryMode.detailed,
          [
            ChapterSummary('Bölüm 1: Çiçekler', [
              SummaryExcerpt('Fen kitabı', 1, 'Arılar polen taşır.'),
            ]),
          ],
          [SummaryExcerpt('Fen kitabı', 2, 'Akarsular kum taşır.')],
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Genel kitap özeti'), findsOneWidget);
      expect(find.text('Bölüm 1: Çiçekler'), findsOneWidget);
      expect(find.text('Fen kitabı · Sayfa 1'), findsOneWidget);
      expect(find.text('Fen kitabı · Sayfa 2'), findsOneWidget);
      expect(find.text('Arılar polen taşır.'), findsOneWidget);

      service.result = Completer<BookSummary>();
      tester.widget<FilledButton>(button).onPressed!();
      service.result.completeError(
        const DocumentException('Sunucudan zamanında yanıt alınamadı.'),
      );
      await tester.pumpAndSettle();
      expect(find.text('Sunucudan zamanında yanıt alınamadı.'), findsOneWidget);
      expect(tester.widget<FilledButton>(button).onPressed, isNotNull);
    },
  );
}
