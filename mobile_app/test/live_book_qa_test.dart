import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_book_analyzer/services/document_service.dart';

void main() {
  const id = String.fromEnvironment('QA_DOCUMENT_ID');
  const base = String.fromEnvironment(
    'QA_API_ADDRESS',
    defaultValue: 'http://127.0.0.1:8000',
  );
  test(
    'compares live FastAPI and Flutter questions against an existing book',
    () async {
      const service = DocumentService(baseAddress: base);
      const plain = 'Yuklenen sayfalarda hangi olay anlatilmaktadir?';
      const accented = 'Yüklenen sayfalarda hangi olay anlatılmaktadır?';
      for (final question in [plain, accented]) {
        final answer = await service.ask(id, question);
        expect(answer.citations, isNotEmpty, reason: question);
        expect(answer.citations.map((item) => item.page).toSet(), {2});
      }
      final detailed = await service.ask(id, 'Sopa nereye çarptı?');
      final detailPages = detailed.citations.map((item) => item.page).toSet();
      stderr.writeln('Ayrıntılı soru için kaynak sayfalar: $detailPages');
      if (detailPages.isNotEmpty) {
        expect(detailPages, {2});
      } else {
        expect(detailed.text, contains('yeterli bilgi yok'));
      }
      final missing = await service.ask(
        id,
        'Bu kitapta Mars gezegeninin yörünge süresi kaç gündür?',
      );
      expect(missing.citations, isEmpty);
      expect(missing.text, contains('yeterli bilgi yok'));

      final client = HttpClient();
      addTearDown(() => client.close(force: true));
      final request = await client.postUrl(
        Uri.parse('$base/documents/$id/ask'),
      );
      request.headers.contentType = ContentType.json;
      request.add(utf8.encode(jsonEncode({'question': plain})));
      final response = await request.close();
      expect(response.statusCode, 200);
      final result =
          jsonDecode(await utf8.decoder.bind(response).join())
              as Map<String, dynamic>;
      expect(
        (result['citations'] as List).map((item) => item['page']).toSet(),
        {2},
      );
    },
    skip: id.isEmpty,
    timeout: const Timeout(Duration(minutes: 12)),
  );
}
