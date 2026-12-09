import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:smart_book_analyzer/app.dart';
import 'package:smart_book_analyzer/models/health_status.dart';
import 'package:smart_book_analyzer/services/health_service.dart';

class _FakeHealthService extends HealthService {
  int calls = 0;

  @override
  Future<HealthStatus> check() async {
    calls++;
    return calls == 1
        ? const HealthStatus(HealthState.unavailable, 'Sunucuya ulaşılamadı.')
        : const HealthStatus(HealthState.available, 'Sunucuya bağlanıldı.');
  }
}

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));
  testWidgets('retries health check and displays the new result', (
    tester,
  ) async {
    final service = _FakeHealthService();
    await tester.pumpWidget(BookAnalyzerApp(healthService: service));
    await tester.pumpAndSettle();
    expect(find.text('Sunucuya ulaşılamadı.'), findsOneWidget);
    await tester.tap(find.byTooltip('Bağlantıyı yenile'));
    await tester.pumpAndSettle();
    expect(find.text('Sunucuya bağlanıldı.'), findsOneWidget);
    expect(service.calls, 2);
  });

  testWidgets('navigates through all screens and switches theme', (
    tester,
  ) async {
    await tester.pumpWidget(
      BookAnalyzerApp(healthService: _FakeHealthService()),
    );
    await tester.pumpAndSettle();
    final nav = find.byType(NavigationBar);
    for (final (label, heading) in [
      ('Kitaplarım', 'Kitap koleksiyonu'),
      ('Kitap Ekle', 'Kitap adı'),
      ('Soru-Cevap', 'Kaynaklı soru-cevap'),
      ('Özetleme', 'Kitap özeti'),
      ('Ana sayfa', 'Kitap çalışma alanı'),
    ]) {
      await tester.tap(find.descendant(of: nav, matching: find.text(label)));
      await tester.pumpAndSettle();
      expect(find.text(heading), findsOneWidget);
    }
    await tester.tap(find.byTooltip('Koyu temaya geç'));
    await tester.pumpAndSettle();
    expect(Theme.of(tester.element(nav)).brightness, Brightness.dark);
    await tester.tap(find.byTooltip('Açık temaya geç'));
    await tester.pumpAndSettle();
    expect(Theme.of(tester.element(nav)).brightness, Brightness.light);
  });
}
