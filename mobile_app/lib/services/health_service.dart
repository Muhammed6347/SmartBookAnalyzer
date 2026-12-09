import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

import '../models/health_status.dart';

class HealthService {
  const HealthService({
    this.baseAddress = 'http://10.0.2.2:8000',
    this.timeout = const Duration(seconds: 5),
  });

  final String baseAddress;
  final Duration timeout;

  /// Checks the local API contract and maps connection failures to Turkish.
  Future<HealthStatus> check() async {
    if (!kDebugMode) {
      return const HealthStatus(
        HealthState.disabled,
        'Yerel sunucu bağlantısı yalnızca debug sürümünde kullanılabilir.',
      );
    }
    final client = HttpClient()..connectionTimeout = timeout;
    try {
      return await _request(client).timeout(timeout);
    } on TimeoutException {
      return const HealthStatus(
        HealthState.unavailable,
        'Sunucudan zamanında yanıt alınamadı.',
      );
    } on SocketException {
      return const HealthStatus(
        HealthState.unavailable,
        'Sunucuya ulaşılamadı. FastAPI’nin çalıştığını kontrol edin.',
      );
    } on HttpException {
      return const HealthStatus(
        HealthState.unavailable,
        'Sunucuyla iletişim kesildi. Tekrar deneyin.',
      );
    } on FormatException {
      return const HealthStatus(
        HealthState.unavailable,
        'Sunucu beklenen sağlık yanıtını döndürmedi.',
      );
    } finally {
      client.close(force: true);
    }
  }

  Future<HealthStatus> _request(HttpClient client) async {
    final request = await client.getUrl(
      Uri.parse(baseAddress).resolve('/health'),
    );
    request.followRedirects = false;
    request.headers.set(HttpHeaders.acceptHeader, 'application/json');
    final response = await request.close();
    if (response.statusCode != HttpStatus.ok) {
      return HealthStatus(
        HealthState.unavailable,
        'Sunucu HTTP ${response.statusCode} yanıtı verdi.',
      );
    }
    final data = jsonDecode(await utf8.decoder.bind(response).join());
    if (data is! Map<String, dynamic> || data['status'] != 'ok') {
      throw const FormatException('Unexpected health response');
    }
    return const HealthStatus(HealthState.available, 'Sunucuya bağlanıldı.');
  }
}
