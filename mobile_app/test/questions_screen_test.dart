import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:smart_book_analyzer/models/book.dart';
import 'package:smart_book_analyzer/models/book_answer.dart';
import 'package:smart_book_analyzer/screens/questions_screen.dart';
import 'package:smart_book_analyzer/services/document_service.dart';

class _Questions extends DocumentService {
  final calls = <(String, String)>[];
  Completer<BookAnswer> result = Completer<BookAnswer>();

  @override
  Future<BookAnswer> ask(String id, String question) {
    calls.add((id, question));
    return result.future;
  }

  @override
  Future<BookAnswer> askWithStrategy(
    String id,
    String question, {
    bool grounded = false,
  }) => ask(id, question);
}

void main() {
  testWidgets(
    'uses the selected UUID, prevents repeated requests and shows sources',
    (tester) async {
      final service = _Questions();
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: QuestionsScreen(
              books: Future.value(const [
                SavedBook(id: 'first', title: 'Fen kitabı'),
                SavedBook(id: 'second', title: 'Gökyüzü'),
              ]),
              service: service,
              onAddBook: () {},
              onReloadBooks: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      final submit = find.widgetWithText(FilledButton, 'Soruyu gönder');
      expect(tester.widget<FilledButton>(submit).onPressed, isNull);
      await tester.tap(find.byIcon(Icons.arrow_drop_down));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Fen kitabı').last);
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), '   ');
      await tester.pump();
      expect(tester.widget<FilledButton>(submit).onPressed, isNull);

      await tester.enterText(find.byType(TextField), ' Arılar ne taşır? ');
      await tester.pump();
      final action = tester.widget<FilledButton>(submit).onPressed!;
      action();
      action();
      await tester.pump();
      expect(service.calls, [('first', 'Arılar ne taşır?')]);
      expect(find.byType(LinearProgressIndicator), findsOneWidget);
      expect(tester.widget<FilledButton>(submit).onPressed, isNull);

      service.result.complete(
        const BookAnswer('Arılar polen taşır.', [
          BookCitation('Fen kitabı', 1, 'Arılar polen taşır.'),
        ]),
      );
      await tester.pumpAndSettle();
      expect(find.text('Fen kitabı · Sayfa 1'), findsOneWidget);
      expect(find.text('Kaynak sayfalar'), findsOneWidget);

      service.result = Completer<BookAnswer>();
      await tester.enterText(find.byType(TextField), 'Şehrin nüfusu kaç?');
      await tester.pump();
      tester.widget<FilledButton>(submit).onPressed!();
      service.result.complete(const BookAnswer('Yetersiz.', []));
      await tester.pumpAndSettle();
      expect(
        find.text('Kaynaklarda bu soruyu yanıtlamak için yeterli bilgi yok.'),
        findsOneWidget,
      );
      expect(find.text('Kaynak sayfalar'), findsNothing);

      service.result = Completer<BookAnswer>();
      tester.widget<FilledButton>(submit).onPressed!();
      service.result.completeError(
        const DocumentException('Sunucudan zamanında yanıt alınamadı.'),
      );
      await tester.pumpAndSettle();
      expect(find.text('Sunucudan zamanında yanıt alınamadı.'), findsOneWidget);
      expect(tester.widget<FilledButton>(submit).onPressed, isNotNull);
    },
  );
}
