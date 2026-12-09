import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_book_analyzer/models/health_status.dart';
import 'package:smart_book_analyzer/services/health_service.dart';

void main() {
  test('uses the Android emulator host address by default', () {
    expect(const HealthService().baseAddress, 'http://10.0.2.2:8000');
  });

  for (final (code, body, expected) in [
    (200, '{"status":"ok"}', HealthState.available),
    (200, '{"status":"other"}', HealthState.unavailable),
    (503, '{}', HealthState.unavailable),
  ]) {
    test('requests /health and checks HTTP $code with $body', () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));
      final served = server.first.then((request) async {
        expect(request.method, 'GET');
        expect(request.uri.path, '/health');
        request.response
          ..statusCode = code
          ..write(body);
        await request.response.close();
      });
      final result = await HealthService(
        baseAddress: 'http://127.0.0.1:${server.port}',
      ).check();
      await served;
      expect(result.state, expected);
      if (code == 503) expect(result.message, contains('HTTP 503'));
    });
  }

  test('reports a stalled response in Turkish', () async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    server.listen((_) {});
    final result = await HealthService(
      baseAddress: 'http://127.0.0.1:${server.port}',
      timeout: const Duration(milliseconds: 100),
    ).check();
    expect(result.state, HealthState.unavailable);
    expect(result.message, contains('zamanında'));
  });

  const verifyLiveApi = bool.fromEnvironment('VERIFY_LIVE_API');
  if (verifyLiveApi) {
    test(
      'connects to the running FastAPI server on the development host',
      () async {
        final result = await const HealthService(
          baseAddress: 'http://127.0.0.1:8000',
        ).check();
        expect(result.state, HealthState.available, reason: result.message);
      },
    );
  }
}
