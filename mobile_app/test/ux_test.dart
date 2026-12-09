import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';
import 'package:smart_book_analyzer/app_theme.dart';
import 'package:smart_book_analyzer/models/book.dart';
import 'package:smart_book_analyzer/models/book_answer.dart';
import 'package:smart_book_analyzer/models/book_summary.dart';
import 'package:smart_book_analyzer/screens/add_book_screen.dart';
import 'package:smart_book_analyzer/screens/library_screen.dart';
import 'package:smart_book_analyzer/screens/questions_screen.dart';
import 'package:smart_book_analyzer/screens/summary_screen.dart';
import 'package:smart_book_analyzer/widgets/reading_components.dart';

import 'books_test.dart' show TestDocuments, TestPicker, sample;

class _Documents extends TestDocuments {
  int detailsCalls = 0;
  int uploadCalls = 0;
  int askCalls = 0;
  final uploadResult = Completer<SavedBook>();

  @override
  Future<BookDetails> getDetails(String id) {
    detailsCalls++;
    return super.getDetails(id);
  }

  @override
  Future<SavedBook> upload(
    String title,
    List<XFile> pages,
    OcrProfile profile,
  ) {
    uploadCalls++;
    return uploadResult.future;
  }

  @override
  Future<BookAnswer> ask(String id, String question) async {
    askCalls++;
    return const BookAnswer('Arılar polen taşır.', [
      BookCitation('Doğa kitabı', 2, 'Arılar çiçeklerden polen taşır.'),
    ]);
  }

  @override
  Future<BookSummary> summarize(String id, SummaryMode mode) async =>
      BookSummary(
        sample.title,
        mode,
        const [
          ChapterSummary('Bölüm 1: Çiçekler', [
            SummaryExcerpt('Doğa kitabı', 2, 'Arılar polen taşır.'),
          ]),
        ],
        const [SummaryExcerpt('Doğa kitabı', 2, 'Arılar polen taşır.')],
        discardedExcerpts: 2,
      );
}

Widget _host(Widget child, {Brightness brightness = Brightness.light}) =>
    MaterialApp(
      theme: buildAppTheme(brightness),
      home: Scaffold(body: child),
    );

Future<void> _selectBook(WidgetTester tester) async {
  await tester.ensureVisible(find.byIcon(Icons.arrow_drop_down));
  await tester.tap(find.byIcon(Icons.arrow_drop_down));
  await tester.pumpAndSettle();
  await tester.tap(find.text(sample.title).last);
  await tester.pumpAndSettle();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  String? copied;
  setUp(() {
    copied = null;
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(SystemChannels.platform, (call) async {
          if (call.method == 'Clipboard.setData') {
            copied = (call.arguments as Map)['text'] as String;
          }
          return null;
        });
  });
  tearDown(
    () => TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(SystemChannels.platform, null),
  );

  testWidgets(
    'Turkish search retains cached metadata and copies the original UUID',
    (tester) async {
      final service = _Documents();
      await tester.pumpWidget(
        _host(
          LibraryScreen(
            books: Future.value(const [
              sample,
              SavedBook(id: 'other', title: 'IŞIK ve İNCİ'),
            ]),
            service: service,
            onReload: () {},
            onAdd: () {},
            onSaved: (_) async {},
          ),
        ),
      );
      await tester.pumpAndSettle();
      final search = find.byType(TextField);
      await tester.enterText(search, 'ışık');
      await tester.pumpAndSettle();
      expect(find.text('IŞIK ve İNCİ'), findsOneWidget);
      expect(find.text(sample.title), findsNothing);
      await tester.enterText(search, 'inci');
      await tester.pumpAndSettle();
      expect(find.text('IŞIK ve İNCİ'), findsOneWidget);
      await tester.enterText(search, 'DOĞA');
      await tester.pumpAndSettle();
      await tester.tap(find.text('Sayfa ve OCR bilgilerini göster'));
      await tester.pumpAndSettle();
      expect(service.detailsCalls, 1);
      await tester.enterText(search, 'bulunmayan');
      await tester.pumpAndSettle();
      expect(
        find.textContaining('Aramana uygun kitap bulunamadı'),
        findsOneWidget,
      );
      await tester.enterText(search, 'doga');
      await tester.pumpAndSettle();
      expect(
        find.text('2 sayfa · Tek sütun, gri tonlama · PSM 6'),
        findsOneWidget,
      );
      expect(service.detailsCalls, 1);
      await tester.tap(find.text(sample.title));
      await tester.pumpAndSettle();
      expect(service.detailsCalls, 1);
      await tester.ensureVisible(find.text('Kimliği kopyala'));
      await tester.tap(find.text('Kimliği kopyala'));
      await tester.pumpAndSettle();
      expect(copied, sample.id);
      expect(find.text('Doküman kimliği panoya kopyalandı.'), findsOneWidget);
      expect(find.text('Sayfa 1'), findsOneWidget);
      expect(find.text('Sayfa 2'), findsOneWidget);
    },
  );

  testWidgets(
    'empty upload fields block requests and a pending upload blocks resubmission',
    (tester) async {
      final service = _Documents();
      var saved = false;
      await tester.pumpWidget(
        _host(
          AddBookScreen(
            service: service,
            picker: TestPicker(),
            onSaved: (_) async {
              saved = true;
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      final submit = find.widgetWithText(FilledButton, 'Kitabı yükle');
      await tester.ensureVisible(submit);
      await tester.tap(submit);
      await tester.pumpAndSettle();
      expect(find.text('Kitap adını girin.'), findsOneWidget);
      expect(service.uploadCalls, 0);
      await tester.enterText(find.byType(TextFormField), sample.title);
      await tester.pumpAndSettle();
      await tester.ensureVisible(submit);
      await tester.tap(submit);
      await tester.pumpAndSettle();
      expect(find.text('En az bir sayfa seçin.'), findsOneWidget);
      expect(service.uploadCalls, 0);
      await tester.ensureVisible(find.text('Galeri'));
      await tester.tap(find.text('Galeri'));
      await tester.pumpAndSettle();
      expect(find.text('Sayfa 1'), findsOneWidget);
      expect(find.text('Sayfa 2'), findsOneWidget);
      final action = tester.widget<FilledButton>(submit).onPressed!;
      action();
      action();
      await tester.pump();
      expect(service.uploadCalls, 1);
      expect(tester.widget<FilledButton>(submit).onPressed, isNull);
      expect(find.byType(LinearProgressIndicator), findsOneWidget);
      service.uploadResult.complete(sample);
      await tester.pumpAndSettle();
      expect(saved, isTrue);
    },
  );

  for (final brightness in Brightness.values) {
    testWidgets(
      'copies cited answer and full summary at small size in $brightness',
      (tester) async {
        await tester.binding.setSurfaceSize(const Size(320, 640));
        addTearDown(() => tester.binding.setSurfaceSize(null));
        tester.platformDispatcher.textScaleFactorTestValue = 1.6;
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        final service = _Documents();
        await tester.pumpWidget(
          _host(
            QuestionsScreen(
              books: Future.value(const [sample]),
              service: service,
              onAddBook: () {},
              onReloadBooks: () {},
            ),
            brightness: brightness,
          ),
        );
        await tester.pumpAndSettle();
        await _selectBook(tester);
        final send = find.widgetWithText(FilledButton, 'Soruyu gönder');
        await tester.enterText(find.byType(TextField), '   ');
        await tester.pump();
        expect(tester.widget<FilledButton>(send).onPressed, isNull);
        expect(service.askCalls, 0);
        await tester.enterText(find.byType(TextField), 'Arılar ne taşır?');
        await tester.pumpAndSettle();
        await tester.ensureVisible(send);
        await tester.tap(send);
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.text('Cevabı kopyala'));
        await tester.tap(find.text('Cevabı kopyala'));
        await tester.pumpAndSettle();
        expect(copied, contains('Arılar polen taşır.'));
        expect(copied, contains('[Doğa kitabı, Sayfa 2]'));
        expect(copied, contains('Arılar çiçeklerden polen taşır.'));
        expect(find.text('Cevap panoya kopyalandı.'), findsOneWidget);
        expect(tester.takeException(), isNull);
        await tester.pump(const Duration(seconds: 5));
        await tester.pumpAndSettle();

        await tester.pumpWidget(
          _host(
            SummaryScreen(
              books: Future.value(const [sample]),
              service: service,
              onAddBook: () {},
              onReloadBooks: () {},
            ),
            brightness: brightness,
          ),
        );
        await tester.pumpAndSettle();
        await _selectBook(tester);
        final chips = find.byType(ChoiceChip);
        expect(
          tester.getSize(chips.at(0)).width,
          tester.getSize(chips.at(1)).width,
        );
        await tester.ensureVisible(find.text('Ayrıntılı'));
        await tester.tap(find.text('Ayrıntılı'));
        await tester.pumpAndSettle();
        expect(
          tester
              .widget<ChoiceChip>(find.widgetWithText(ChoiceChip, 'Ayrıntılı'))
              .selected,
          isTrue,
        );
        await tester.ensureVisible(find.text('Özet oluştur'));
        await tester.tap(find.text('Özet oluştur'));
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.text('Özeti kopyala'));
        await tester.tap(find.text('Özeti kopyala'));
        await tester.pumpAndSettle();
        expect(copied, contains('Genel kitap özeti'));
        expect(copied, contains('Bölüm 1: Çiçekler'));
        expect(copied, contains('[Doğa kitabı, Sayfa 2]'));
        expect(copied, contains('Ayrıntılı'));
        expect(find.text('Özet panoya kopyalandı.'), findsOneWidget);
        expect(
          find.text('OCR kalite kontrolünde elenen alıntı: 2'),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
      },
    );
  }

  testWidgets('clipboard failure gives a Turkish error message', (
    tester,
  ) async {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(SystemChannels.platform, (call) async {
          if (call.method == 'Clipboard.setData') {
            throw PlatformException(code: 'unavailable');
          }
          return null;
        });
    await tester.pumpWidget(
      _host(
        const CopyTextButton(
          text: 'Özgün metin',
          label: 'Kopyala',
          successMessage: 'Kopyalandı.',
        ),
      ),
    );
    await tester.tap(find.text('Kopyala'));
    await tester.pumpAndSettle();
    expect(find.text('Panoya kopyalanamadı. Tekrar deneyin.'), findsOneWidget);
  });
}
