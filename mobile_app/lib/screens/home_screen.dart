import 'package:flutter/material.dart';

import '../models/health_status.dart';
import '../services/health_service.dart';
import '../widgets/page_content.dart';
import '../widgets/server_status_card.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({
    super.key,
    required this.healthService,
    required this.onNavigate,
  });

  final HealthService healthService;
  final ValueChanged<int> onNavigate;

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  static const _checking = HealthStatus(
    HealthState.checking,
    'Bağlantı kontrol ediliyor…',
  );
  HealthStatus _status = _checking;

  @override
  void initState() {
    super.initState();
    _check();
  }

  Future<void> _check() async {
    if (_status.state != HealthState.checking) {
      setState(() => _status = _checking);
    }
    final status = await widget.healthService.check();
    if (mounted) setState(() => _status = status);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return PageContent(
      children: [
        DecoratedBox(
          decoration: BoxDecoration(
            color: colors.primary,
            borderRadius: BorderRadius.circular(26),
          ),
          child: Padding(
            padding: const EdgeInsets.all(20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(
                      Icons.auto_stories_outlined,
                      size: 28,
                      color: colors.onPrimary,
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Text(
                        'Kitap çalışma alanı',
                        style: theme.textTheme.titleLarge?.copyWith(
                          color: colors.onPrimary,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Text(
                  'Sayfalarını yükle, kaynaklarına sor ve önemli alıntıları incele.',
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: colors.onPrimary,
                  ),
                ),
                const SizedBox(height: 16),
                FilledButton.tonalIcon(
                  onPressed: () => widget.onNavigate(1),
                  icon: const Icon(Icons.menu_book_outlined),
                  label: const Text('Kitaplarıma git'),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),
        ServerStatusCard(status: _status, onRefresh: _check),
        const SizedBox(height: 24),
        Text('Çalışmaya devam et', style: theme.textTheme.titleLarge),
        const SizedBox(height: 12),
        for (final (icon, title, description, destination) in [
          (
            Icons.add_photo_alternate_outlined,
            'Yeni kitap ekle',
            'Kamera veya galeriden sayfa yükle',
            2,
          ),
          (
            Icons.menu_book_outlined,
            'Koleksiyonu aç',
            'Kayıtlı kitapları ve sayfalarını incele',
            1,
          ),
          (
            Icons.forum_outlined,
            'Kitabına soru sor',
            'Cevabı kaynak sayfalarla birlikte gör',
            3,
          ),
          (
            Icons.article_outlined,
            'Özet hazırla',
            'Kısa veya ayrıntılı kaynak alıntıları',
            4,
          ),
        ])
          Card.outlined(
            child: ListTile(
              contentPadding: const EdgeInsets.symmetric(
                horizontal: 20,
                vertical: 8,
              ),
              leading: Icon(icon, color: colors.primary),
              title: Text(title, style: theme.textTheme.titleMedium),
              subtitle: Text(description),
              trailing: const Icon(Icons.arrow_forward, size: 20),
              onTap: () => widget.onNavigate(destination),
            ),
          ),
      ],
    );
  }
}
