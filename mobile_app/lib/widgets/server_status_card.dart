import 'package:flutter/material.dart';

import '../models/health_status.dart';

class ServerStatusCard extends StatelessWidget {
  const ServerStatusCard({
    super.key,
    required this.status,
    required this.onRefresh,
  });

  final HealthStatus status;
  final VoidCallback onRefresh;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final (icon, color) = switch (status.state) {
      HealthState.checking => (Icons.sync, scheme.primary),
      HealthState.available => (Icons.check_circle_outline, scheme.primary),
      HealthState.unavailable => (Icons.cloud_off_outlined, scheme.error),
      HealthState.disabled => (Icons.info_outline, scheme.onSurfaceVariant),
    };
    return Card.outlined(
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Row(
          children: [
            Icon(icon, color: color),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Sunucu durumu',
                    style: Theme.of(context).textTheme.titleSmall,
                  ),
                  Semantics(liveRegion: true, child: Text(status.message)),
                ],
              ),
            ),
            IconButton(
              tooltip: 'Bağlantıyı yenile',
              onPressed:
                  status.state == HealthState.checking ||
                      status.state == HealthState.disabled
                  ? null
                  : onRefresh,
              icon: const Icon(Icons.refresh),
            ),
          ],
        ),
      ),
    );
  }
}
