import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:smart_book_analyzer/models/book.dart';
import 'package:smart_book_analyzer/models/book_answer.dart';
import 'package:smart_book_analyzer/models/book_summary.dart';
import 'package:smart_book_analyzer/screens/add_book_screen.dart';
import 'package:smart_book_analyzer/screens/book_details_screen.dart';
import 'package:smart_book_analyzer/screens/library_screen.dart';
import 'package:smart_book_analyzer/screens/questions_screen.dart';
import 'package:smart_book_analyzer/screens/summary_screen.dart';
import 'package:smart_book_analyzer/services/book_store.dart';
import 'package:smart_book_analyzer/services/document_service.dart';

import 'books_test.dart' show TestPicker, sample, sampleId;

class _ExtendedService extends DocumentService {
  bool groundedAskCalled = false;
  SummaryStrategy? requestedStrategy;

  @override
  Future<BookAnswer> ask(String id, String question) async {
    groundedAskCalled = false;
    return const BookAnswer('“Arılar polen taşır.” [Doğa kitabı, s. 1]', [
      BookCitation('Doğa kitabı', 1, 'Arılar polen taşır.'),
    ]);
  }

  @override
  Future<BookAnswer> askWithStrategy(
    String id,
    String question, {
    bool grounded = false,
  }) async {
    groundedAskCalled = grounded;
    return const BookAnswer('Arılar çiçeklerden polen taşır.', [
      BookCitation('Doğa kitabı', 1, 'Arılar polen taşır.'),
    ]);
  }

  @override
  Future<BookSummary> summarize(String id, SummaryMode mode) async {
    requestedStrategy = SummaryStrategy.extractive;
    return BookSummary(
      sample.title,
      mode,
      const [
        ChapterSummary('Bölüm 1: Doğa', [
          SummaryExcerpt('Doğa kitabı', 1, 'Arılar polen taşır.'),
        ]),
      ],
      const [SummaryExcerpt('Doğa kitabı', 1, 'Arılar polen taşır.')],
    );
  }

  @override
  Future<BookSummary> summarizeWithStrategy(
    String id,
    SummaryMode mode, {
    SummaryStrategy strategy = SummaryStrategy.extractive,
  }) async {
    requestedStrategy = strategy;
    return BookSummary(
      sample.title,
      mode,
      const [
        ChapterSummary(
          'Bölüm 1: Doğa',
          [SummaryExcerpt('Doğa kitabı', 1, 'Arılar polen taşır.')],
          summaryText: 'Arılar polen taşır.',
          summaryKind: 'source_sentences',
        ),
      ],
      const [SummaryExcerpt('Doğa kitabı', 1, 'Arılar polen taşır.')],
      strategy: 'grounded',
      summaryText: 'Arılar bitkilerin tozlaşmasına yardımcı olur.',
      fallback: false,
    );
  }
}

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test('BookStore remove and replaceAll update local library cleanly', () async {
    const second = SavedBook(
      id: '2267a211-2cfe-4445-bfda-e4184f974fab',
      title: 'İkinci',
    );
    await const BookStore().replaceAll([sample, sample, second]);
    expect((await const BookStore().load()).map((b) => b.id), [
      sampleId,
      second.id,
    ]);
    await const BookStore().remove(sampleId);
    expect((await const BookStore().load()).map((b) => b.id), [second.id]);
  });

  testWidgets('AddBookScreen defaults to autoQuality OCR profile', (
    tester,
  ) async {
    OcrProfile? chosen;
    final picker = _SinglePicker();
    final service = _UploadCapture((p) => chosen = p);
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: AddBookScreen(
            service: service,
            picker: picker,
            onSaved: (_) async {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextFormField), sample.title);
    await tester.tap(find.text('Galeri'));
    await tester.pumpAndSettle();
    final submit = find.text('Kitabı yükle');
    await tester.ensureVisible(submit);
    await tester.tap(submit);
    await tester.pumpAndSettle();
    expect(chosen, OcrProfile.autoQuality);
  });

  testWidgets('QuestionsScreen and SummaryScreen default to grounded and toggle off', (
    tester,
  ) async {
    final service = _ExtendedService();
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: QuestionsScreen(
            books: Future.value(const [sample]),
            service: service,
            onAddBook: () {},
            onReloadBooks: () {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byIcon(Icons.arrow_drop_down));
    await tester.pumpAndSettle();
    await tester.tap(find.text(sample.title).last);
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'Arılar ne yapar?');
    await tester.pump();
    await tester.tap(find.text('Soruyu gönder'));
    await tester.pumpAndSettle();
    expect(service.groundedAskCalled, isTrue);
    expect(find.text('Arılar çiçeklerden polen taşır.'), findsOneWidget);

    await tester.tap(find.text('Doğal ve kaynak doğrulamalı yanıt'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Soruyu gönder'));
    await tester.pumpAndSettle();
    expect(service.groundedAskCalled, isFalse);

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SummaryScreen(
            books: Future.value(const [sample]),
            service: service,
            onAddBook: () {},
            onReloadBooks: () {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byIcon(Icons.arrow_drop_down));
    await tester.pumpAndSettle();
    await tester.tap(find.text(sample.title).last);
    await tester.pumpAndSettle();
    await tester.tap(find.text('Özet oluştur'));
    await tester.pumpAndSettle();
    expect(service.requestedStrategy, SummaryStrategy.grounded);
    expect(
      find.text('Arılar bitkilerin tozlaşmasına yardımcı olur.'),
      findsOneWidget,
    );

    await tester.tap(find.text('Kaynaklı doğal özet'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Özet oluştur'));
    await tester.pumpAndSettle();
    expect(service.requestedStrategy, SummaryStrategy.extractive);
  });

  testWidgets(
    'LibraryScreen syncs and BookDetailsScreen deletes after confirmation',
    (tester) async {
      var synced = false;
      SavedBook? deleted;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: LibraryScreen(
              books: Future.value(const [sample]),
              service: _ExtendedService(),
              onReload: () {},
              onAdd: () {},
              onSaved: (_) async {},
              onSyncServer: () async {
                synced = true;
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.text('Sunucudaki kitapları getir'));
      await tester.tap(find.text('Sunucudaki kitapları getir'));
      await tester.pumpAndSettle();
      expect(synced, isTrue);

      await tester.pumpWidget(
        MaterialApp(
          home: BookDetailsScreen(
            book: sample,
            service: _ExtendedService(),
            initialDetails: Future.value(
              const BookDetails(
                sample,
                OcrProfile.singleColumnGray,
                6,
                [BookPage(1, false)],
                ocrStrategy: 'auto_quality',
                embedder: 'local',
              ),
            ),
            onDelete: (book) async {
              deleted = book;
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('OCR profili: Otomatik kalite'), findsOneWidget);
      expect(find.text('İndeks sağlayıcısı: local'), findsOneWidget);
      await tester.tap(find.text('Kitabı sil'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Sil'));
      await tester.pumpAndSettle();
      expect(deleted?.id, sampleId);
    },
  );
}

class _SinglePicker extends TestPicker {
  @override
  Future<List<XFile>> pick({required bool camera, required int limit}) async => [
    XFile('p1.png'),
  ];
}

class _UploadCapture extends DocumentService {
  _UploadCapture(this.onProfile);
  final void Function(OcrProfile) onProfile;

  @override
  Future<SavedBook> upload(
    String title,
    List<XFile> pages,
    OcrProfile profile,
  ) async {
    onProfile(profile);
    return sample;
  }
}
