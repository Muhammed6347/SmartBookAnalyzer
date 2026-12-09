import 'package:flutter/material.dart';

import '../models/book.dart';
import '../services/document_service.dart';
import '../widgets/page_content.dart';
import '../widgets/reading_components.dart';

class BookDetailsScreen extends StatefulWidget {
  const BookDetailsScreen({
    super.key,
    required this.book,
    required this.service,
    this.initialDetails,
    this.onDelete,
  });

  final SavedBook book;
  final DocumentService service;
  final Future<BookDetails>? initialDetails;
  final Future<void> Function(SavedBook)? onDelete;

  @override
  State<BookDetailsScreen> createState() => _BookDetailsScreenState();
}

class _BookDetailsScreenState extends State<BookDetailsScreen> {
  late Future<BookDetails> _details =
      widget.initialDetails ?? widget.service.getDetails(widget.book.id);
  bool _deleting = false;
  String? _deleteError;

  Future<void> _confirmAndDelete() async {
    final onDelete = widget.onDelete;
    if (onDelete == null || _deleting) return;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) => AlertDialog(
        title: const Text('Kitabı sil'),
        content: Text(
          '“${widget.book.title}” sunucudan ve bu cihazdan silinecek. Devam edilsin mi?',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(dialogContext).pop(false),
            child: const Text('Vazgeç'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(dialogContext).pop(true),
            child: const Text('Sil'),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    setState(() {
      _deleting = true;
      _deleteError = null;
    });
    try {
      await onDelete(widget.book);
      if (mounted) Navigator.of(context).pop();
    } on DocumentException catch (error) {
      if (mounted) {
        setState(() => _deleteError = error.message);
      }
    } on Exception {
      if (mounted) {
        setState(() => _deleteError = 'Kitap silinemedi. Tekrar deneyin.');
      }
    } finally {
      if (mounted) setState(() => _deleting = false);
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Kitap ayrıntıları')),
    body: SafeArea(
      child: FutureBuilder<BookDetails>(
        future: _details,
        builder: (context, snapshot) {
          if (snapshot.connectionState != ConnectionState.done) {
            return const Center(
              child: CircularProgressIndicator(
                semanticsLabel: 'Kitap bilgileri yükleniyor',
              ),
            );
          }
          final error = snapshot.error;
          if (error != null) {
            return PageContent(
              children: [
                Text(
                  error is DocumentException
                      ? error.message
                      : 'Kitap bilgileri alınamadı.',
                ),
                TextButton(
                  onPressed: () => setState(() {
                    _details = widget.service.getDetails(widget.book.id);
                  }),
                  child: const Text('Tekrar dene'),
                ),
              ],
            );
          }
          final details = snapshot.data!;
          return PageContent(
            children: [
              Card.outlined(
                child: Padding(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Text(
                        details.book.title,
                        style: Theme.of(context).textTheme.headlineSmall,
                      ),
                      const SizedBox(height: 12),
                      Text(
                        '${details.pages.length} sayfa · PSM ${details.psm}',
                      ),
                      Text(
                        details.ocrStrategy == 'auto_quality'
                            ? 'OCR profili: Otomatik kalite'
                            : 'OCR profili: ${details.profile.label}',
                      ),
                      if (details.embedder case final embedder?)
                        Text('İndeks sağlayıcısı: $embedder'),
                    ],
                  ),
                ),
              ),
              if (widget.onDelete != null) ...[
                const SizedBox(height: 12),
                if (_deleteError case final error?) ...[
                  MessagePanel(message: error, isError: true),
                  const SizedBox(height: 8),
                ],
                OutlinedButton.icon(
                  onPressed: _deleting ? null : _confirmAndDelete,
                  icon: const Icon(Icons.delete_outline),
                  label: Text(_deleting ? 'Siliniyor…' : 'Kitabı sil'),
                ),
              ],
              const SizedBox(height: 20),
              Text(
                'Doküman kimliği',
                style: Theme.of(context).textTheme.titleSmall,
              ),
              const SizedBox(height: 6),
              SelectableText(
                details.book.id,
                style: Theme.of(context).textTheme.bodySmall,
              ),
              Align(
                alignment: Alignment.centerLeft,
                child: CopyTextButton(
                  text: details.book.id,
                  label: 'Kimliği kopyala',
                  successMessage: 'Doküman kimliği panoya kopyalandı.',
                ),
              ),
              const SizedBox(height: 12),
              for (final page in details.pages)
                Card.outlined(
                  child: ListTile(
                    contentPadding: const EdgeInsets.symmetric(
                      horizontal: 20,
                      vertical: 8,
                    ),
                    leading: const Icon(Icons.article_outlined),
                    title: Text('Sayfa ${page.number}'),
                    subtitle: Text(
                      page.perspectiveCorrected
                          ? 'Perspektif düzeltildi'
                          : 'Özgün perspektif kullanıldı',
                    ),
                  ),
                ),
            ],
          );
        },
      ),
    ),
  );
}
