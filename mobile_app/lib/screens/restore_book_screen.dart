import 'package:flutter/material.dart';

import '../models/book.dart';
import '../services/document_service.dart';
import '../widgets/page_content.dart';
import '../widgets/reading_components.dart';

class RestoreBookScreen extends StatefulWidget {
  const RestoreBookScreen({
    super.key,
    required this.service,
    required this.onSaved,
  });

  final DocumentService service;
  final Future<void> Function(SavedBook) onSaved;

  @override
  State<RestoreBookScreen> createState() => _RestoreBookScreenState();
}

class _RestoreBookScreenState extends State<RestoreBookScreen> {
  final _id = TextEditingController();
  bool _busy = false;
  String? _error;

  @override
  void dispose() {
    _id.dispose();
    super.dispose();
  }

  /// Reconnects a local library entry using the existing backend document.
  Future<void> _restore() async {
    if (_busy) return;
    final id = _id.text.trim().toLowerCase();
    if (!SavedBook.isValidId(id)) {
      setState(() => _error = 'Geçerli bir doküman UUID’si girin.');
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final details = await widget.service.getDetails(id);
      if (!mounted) return;
      await widget.onSaved(details.book);
      if (mounted) Navigator.of(context).pop();
    } on DocumentException catch (error) {
      if (mounted) setState(() => _error = error.message);
    } on Exception {
      if (mounted) setState(() => _error = 'Yerel kitap kaydı yazılamadı.');
    } on StateError {
      if (mounted) setState(() => _error = 'Yerel kitap kaydı yazılamadı.');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Mevcut kitabı bağla')),
    body: SafeArea(
      child: PageContent(
        children: [
          const PageHeading(
            title: 'Kitabını yeniden bağla',
            description: 'Önceki yükleme yanıtındaki doküman UUID’sini girin.',
          ),
          TextField(
            controller: _id,
            enabled: !_busy,
            autocorrect: false,
            enableSuggestions: false,
            decoration: InputDecoration(
              labelText: 'Doküman UUID’si',
              errorText: _error,
              border: const OutlineInputBorder(),
            ),
            onSubmitted: (_) => _restore(),
          ),
          const SizedBox(height: 16),
          if (_busy)
            const LinearProgressIndicator(semanticsLabel: 'Kitap doğrulanıyor'),
          FilledButton(
            onPressed: _busy ? null : _restore,
            child: const Text('Kitabı bağla'),
          ),
        ],
      ),
    ),
  );
}
