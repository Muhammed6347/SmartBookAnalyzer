import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:smart_book_analyzer/app.dart';
import 'package:smart_book_analyzer/app_theme.dart';
import 'package:smart_book_analyzer/models/book_answer.dart';
import 'package:smart_book_analyzer/models/book_summary.dart';

import 'books_test.dart' show TestHealth, TestPicker, TestDocuments, sample;

class _ReadingDocuments extends TestDocuments {
  @override
  Future<BookAnswer> ask(String id, String question) async => const BookAnswer(
    'Arılar polen taşır.',
    [BookCitation('Doğa kitabı', 2, 'Arılar çiçeklerden polen taşır.')],
  );

  @override
  Future<BookSummary> summarize(String id, SummaryMode mode) async =>
      BookSummary(
        'Doğa kitabı',
        mode,
        const [
          ChapterSummary('Bölüm 1', [
            SummaryExcerpt('Doğa kitabı', 2, 'Arılar polen taşır.'),
          ]),
        ],
        const [SummaryExcerpt('Doğa kitabı', 2, 'Arılar polen taşır.')],
        discardedExcerpts: 2,
      );
}

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test('foreground colors meet normal text contrast in both themes', () {
    double contrast(Color a, Color b) {
      final values = [a.computeLuminance(), b.computeLuminance()]..sort();
      return (values.last + 0.05) / (values.first + 0.05);
    }

    for (final brightness in Brightness.values) {
      final scheme = buildAppTheme(brightness).colorScheme;
      for (final pair in [
        (scheme.primary, scheme.onPrimary),
        (scheme.surface, scheme.onSurface),
        (scheme.errorContainer, scheme.onErrorContainer),
        (scheme.primaryContainer, scheme.onPrimaryContainer),
        (scheme.secondaryContainer, scheme.onSecondaryContainer),
        (scheme.surface, scheme.onSurfaceVariant),
        (scheme.surfaceContainer, scheme.onSurface),
      ]) {
        expect(contrast(pair.$1, pair.$2), greaterThanOrEqualTo(4.5));
      }
    }
  });

  for (final dark in [false, true]) {
    testWidgets(
      'source results stay readable in ${dark ? "dark" : "light"} theme',
      (tester) async {
        await tester.binding.setSurfaceSize(const Size(320, 640));
        addTearDown(() => tester.binding.setSurfaceSize(null));
        tester.platformDispatcher.textScaleFactorTestValue = 1.6;
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        SharedPreferences.setMockInitialValues({
          'uploaded_books_v1':
              '[{"document_id":"${sample.id}","title":"${sample.title}"}]',
        });
        await tester.pumpWidget(
          BookAnalyzerApp(
            healthService: const TestHealth(),
            documentService: _ReadingDocuments(),
            pagePicker: TestPicker(),
          ),
        );
        await tester.pumpAndSettle();
        if (dark) {
          await tester.tap(find.byTooltip('Koyu temaya geç'));
          await tester.pumpAndSettle();
        }
        final nav = find.byType(NavigationBar);
        await tester.tap(
          find.descendant(of: nav, matching: find.text('Soru-Cevap')),
        );
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.byIcon(Icons.arrow_drop_down));
        await tester.tap(find.byIcon(Icons.arrow_drop_down));
        await tester.pumpAndSettle();
        await tester.tap(find.text(sample.title).last);
        await tester.pumpAndSettle();
        await tester.enterText(find.byType(TextField), 'Arılar ne taşır?');
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.text('Soruyu gönder'));
        await tester.tap(find.text('Soruyu gönder'));
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.text('Doğa kitabı · Sayfa 2'));
        expect(tester.takeException(), isNull);
        await tester.tap(
          find.descendant(of: nav, matching: find.text('Özetleme')),
        );
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.byIcon(Icons.arrow_drop_down));
        await tester.tap(find.byIcon(Icons.arrow_drop_down));
        await tester.pumpAndSettle();
        await tester.tap(find.text(sample.title).last);
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.text('Özet oluştur'));
        await tester.tap(find.text('Özet oluştur'));
        await tester.pumpAndSettle();
        await tester.ensureVisible(
          find.text('OCR kalite kontrolünde elenen alıntı: 2'),
        );
        expect(find.text('Doğa kitabı · Sayfa 2'), findsNWidgets(2));
        expect(tester.takeException(), isNull);
      },
    );
    testWidgets(
      'small screen, large text and keyboard in ${dark ? "dark" : "light"} theme',
      (tester) async {
        await tester.binding.setSurfaceSize(const Size(320, 640));
        addTearDown(() => tester.binding.setSurfaceSize(null));
        tester.platformDispatcher.textScaleFactorTestValue = 1.6;
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        await tester.pumpWidget(
          BookAnalyzerApp(
            healthService: const TestHealth(),
            documentService: TestDocuments(),
            pagePicker: TestPicker(),
          ),
        );
        await tester.pumpAndSettle();
        if (dark) {
          await tester.tap(find.byTooltip('Koyu temaya geç'));
          await tester.pumpAndSettle();
        }
        final nav = find.byType(NavigationBar);
        for (final label in [
          'Ana sayfa',
          'Kitaplarım',
          'Kitap Ekle',
          'Soru-Cevap',
          'Özetleme',
        ]) {
          await tester.tap(
            find.descendant(of: nav, matching: find.text(label)),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull, reason: label);
        }
        await tester.tap(
          find.descendant(of: nav, matching: find.text('Kitap Ekle')),
        );
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.byType(TextFormField));
        tester.view.viewInsets = const FakeViewPadding(bottom: 220);
        addTearDown(tester.view.resetViewInsets);
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.byType(TextFormField));
        await tester.tap(find.byType(TextFormField));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
      },
    );
  }

  testWidgets('library fetches real metadata only after explicit request', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({
      'uploaded_books_v1':
          '[{"document_id":"${sample.id}","title":"${sample.title}"}]',
    });
    final service = TestDocuments();
    await tester.pumpWidget(
      BookAnalyzerApp(
        healthService: const TestHealth(),
        documentService: service,
        pagePicker: TestPicker(),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.text('Kitaplarım'));
    await tester.pumpAndSettle();
    expect(service.detailId, isNull);
    await tester.tap(find.text('Sayfa ve OCR bilgilerini göster'));
    await tester.pumpAndSettle();
    expect(service.detailId, sample.id);
    expect(
      find.text('2 sayfa · Tek sütun, gri tonlama · PSM 6'),
      findsOneWidget,
    );
  });

  testWidgets('render home previews for visual review', (tester) async {
    const fontPath = String.fromEnvironment('UI_FONT');
    const iconsPath = String.fromEnvironment('UI_ICONS');
    for (final (family, path) in [
      ('Roboto', fontPath),
      ('MaterialIcons', iconsPath),
    ]) {
      if (path.isNotEmpty) {
        await tester.runAsync(() async {
          final loader = FontLoader(family)
            ..addFont(File(path).readAsBytes().then(ByteData.sublistView));
          await loader.load();
        });
      }
    }
    await tester.binding.setSurfaceSize(const Size(390, 844));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final key = GlobalKey();
    await tester.pumpWidget(
      RepaintBoundary(
        key: key,
        child: BookAnalyzerApp(
          healthService: const TestHealth(),
          documentService: TestDocuments(),
          pagePicker: TestPicker(),
        ),
      ),
    );
    await tester.pumpAndSettle();
    for (final mode in ['light', 'dark']) {
      if (mode == 'dark') {
        await tester.tap(find.byTooltip('Koyu temaya geç'));
        await tester.pumpAndSettle();
      }
      final boundary =
          key.currentContext!.findRenderObject()! as RenderRepaintBoundary;
      await tester.runAsync(() async {
        final image = await boundary.toImage();
        final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
        final file = File('build/design_review/home_$mode.png');
        await file.parent.create(recursive: true);
        await file.writeAsBytes(bytes!.buffer.asUint8List());
        image.dispose();
      });
    }
  });
}
