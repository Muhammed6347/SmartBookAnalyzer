import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:smart_book_analyzer/app.dart';
import 'package:smart_book_analyzer/models/book.dart';
import 'package:smart_book_analyzer/models/book_answer.dart';
import 'package:smart_book_analyzer/models/book_summary.dart';
import 'package:smart_book_analyzer/models/health_status.dart';
import 'package:smart_book_analyzer/services/book_store.dart';
import 'package:smart_book_analyzer/services/document_service.dart';
import 'package:smart_book_analyzer/services/health_service.dart';
import 'package:smart_book_analyzer/services/page_picker.dart';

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

class TestPicker extends PagePicker {
  @override
  Future<List<XFile>> recover() async => [];

  @override
  Future<List<XFile>> pick({required bool camera, required int limit}) async =>
      camera
      ? [XFile('camera.jpg')]
      : [XFile('first.png'), XFile('second.png')];
}

class TestDocuments extends DocumentService {
  List<String> uploaded = [];
  OcrProfile? selected;
  String? detailId;

  @override
  Future<SavedBook> upload(
    String title,
    List<XFile> pages,
    OcrProfile profile,
  ) async {
    expect(title, sample.title);
    uploaded = pages.map((item) => item.path).toList();
    selected = profile;
    return sample;
  }

  @override
  Future<BookDetails> getDetails(String id) async {
    detailId = id;
    return BookDetails.fromJson(document());
  }

  @override
  Future<BookAnswer> askWithStrategy(
    String id,
    String question, {
    bool grounded = false,
  }) => ask(id, question);

  @override
  Future<BookSummary> summarizeWithStrategy(
    String id,
    SummaryMode mode, {
    SummaryStrategy strategy = SummaryStrategy.extractive,
  }) => summarize(id, mode);
}

class TestHealth extends HealthService {
  const TestHealth();

  @override
  Future<HealthStatus> check() async =>
      const HealthStatus(HealthState.available, 'Sunucuya bağlanıldı.');
}

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test('saved books reload and UUIDs are deduplicated', () async {
    await const BookStore().save(sample);
    await const BookStore().save(sample);
    final books = await const BookStore().load();
    expect(books.map((book) => book.id), [sampleId]);
  });

  testWidgets(
    'uploads reordered pages, lists the saved book and opens details',
    (tester) async {
      final documents = TestDocuments();
      await tester.pumpWidget(
        BookAnalyzerApp(
          healthService: const TestHealth(),
          documentService: documents,
          pagePicker: TestPicker(),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.text('Kitap Ekle'));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextFormField), sample.title);
      await tester.tap(find.text('Galeri'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Kamera'));
      await tester.pumpAndSettle();
      expect(find.text('Sayfalar (3/10)'), findsOneWidget);
      await tester.ensureVisible(find.byTooltip('Yukarı taşı').at(1));
      await tester.tap(find.byTooltip('Yukarı taşı').at(1));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byTooltip('Sayfayı kaldır').last);
      await tester.tap(find.byTooltip('Sayfayı kaldır').last);
      await tester.pumpAndSettle();
      final profile = find.byType(DropdownButtonFormField<OcrProfile>);
      await tester.ensureVisible(profile);
      await tester.tap(profile);
      await tester.pumpAndSettle();
      await tester.tap(find.text(OcrProfile.singleColumnGray.label).last);
      await tester.pumpAndSettle();
      final upload = find.text('Kitabı yükle');
      await tester.ensureVisible(upload);
      await tester.tap(upload);
      await tester.pumpAndSettle();
      expect(documents.uploaded, ['second.png', 'first.png']);
      expect(documents.selected, OcrProfile.singleColumnGray);
      expect(find.text(sample.title), findsOneWidget);
      await tester.tap(find.text(sample.title));
      await tester.pumpAndSettle();
      expect(documents.detailId, sampleId);
      expect(find.text('2 sayfa · PSM 6'), findsOneWidget);
    },
  );

  testWidgets(
    'restores a server book and reopens both lists without losing prior records',
    (tester) async {
      const existing = SavedBook(
        id: '2267a211-2cfe-4445-bfda-e4184f974fab',
        title: 'Önceki kitap',
      );
      await const BookStore().save(existing);
      final documents = TestDocuments();

      Future<void> openApp() async {
        await tester.pumpWidget(
          BookAnalyzerApp(
            healthService: const TestHealth(),
            documentService: documents,
            pagePicker: TestPicker(),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.text('Kitaplarım'));
        await tester.pumpAndSettle();
      }

      await openApp();
      expect(find.text(existing.title), findsOneWidget);
      await tester.tap(find.text('Mevcut kitabı bağla'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Kitabı bağla'));
      await tester.pumpAndSettle();
      expect(find.text('Geçerli bir doküman UUID’si girin.'), findsOneWidget);
      expect(documents.detailId, isNull);
      await tester.enterText(find.byType(TextField), sampleId.toUpperCase());
      await tester.tap(find.text('Kitabı bağla'));
      await tester.pumpAndSettle();
      expect(documents.detailId, sampleId);
      expect(find.text(sample.title), findsOneWidget);
      expect(find.text(existing.title), findsOneWidget);

      // Discard the widget tree and Dart preferences cache, leaving platform data intact.
      await tester.pumpWidget(const SizedBox.shrink());
      SharedPreferences.resetStatic();
      await openApp();
      expect(find.text(sample.title), findsOneWidget);
      expect(find.text(existing.title), findsOneWidget);
      await tester.tap(find.text('Soru-Cevap'));
      await tester.pumpAndSettle();
      await tester.tap(find.byIcon(Icons.arrow_drop_down));
      await tester.pumpAndSettle();
      expect(find.text(sample.title), findsOneWidget);
      expect(find.text(existing.title), findsOneWidget);
    },
  );
}
