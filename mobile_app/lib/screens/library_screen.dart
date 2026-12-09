import 'package:flutter/material.dart';

import '../models/book.dart';
import '../services/document_service.dart';
import '../widgets/page_content.dart';
import 'book_details_screen.dart';
import 'restore_book_screen.dart';
import '../widgets/reading_components.dart';

class LibraryScreen extends StatefulWidget {
  const LibraryScreen({
    super.key,
    required this.books,
    required this.service,
    required this.onReload,
    required this.onAdd,
    required this.onSaved,
    this.onSyncServer,
    this.onDelete,
  });

  final Future<List<SavedBook>> books;
  final DocumentService service;
  final VoidCallback onReload;
  final VoidCallback onAdd;
  final Future<void> Function(SavedBook) onSaved;
  final Future<void> Function()? onSyncServer;
  final Future<void> Function(SavedBook)? onDelete;

  @override
  State<LibraryScreen> createState() => _LibraryScreenState();
}

class _LibraryScreenState extends State<LibraryScreen> {
  String _query = '';
  bool _syncing = false;
  String? _syncError;
  final Map<String, Future<BookDetails>> _detailsCache = {};

  Future<void> _sync() async {
    final onSync = widget.onSyncServer;
    if (onSync == null || _syncing) return;
    setState(() {
      _syncing = true;
      _syncError = null;
    });
    try {
      await onSync();
      if (mounted) _detailsCache.clear();
    } on DocumentException catch (error) {
      if (mounted) setState(() => _syncError = error.message);
    } on Exception {
      if (mounted) {
        setState(() => _syncError = 'Sunucudaki kitaplar alınamadı.');
      }
    } finally {
      if (mounted) setState(() => _syncing = false);
    }
  }

  String _searchKey(String text) => text
      .replaceAll('İ', 'i')
      .replaceAll('I', 'ı')
      .toLowerCase()
      .replaceAll('\u0307', '')
      .replaceAll('ı', 'i')
      .replaceAll('ç', 'c')
      .replaceAll('ğ', 'g')
      .replaceAll('ö', 'o')
      .replaceAll('ş', 's')
      .replaceAll('ü', 'u')
      .trim();

  @override
  Widget build(BuildContext context) => FutureBuilder<List<SavedBook>>(
    future: widget.books,
    builder: (context, snapshot) => PageContent(
      children: [
        Text(
          'Kitap koleksiyonu',
          style: Theme.of(context).textTheme.headlineSmall,
        ),
        const SizedBox(height: 12),
        TextField(
          decoration: const InputDecoration(
            labelText: 'Kitap adına göre ara',
            prefixIcon: Icon(Icons.search),
            hintText: 'Kitap adı',
          ),
          onChanged: (value) => setState(() => _query = value),
        ),
        const SizedBox(height: 16),
        if (snapshot.connectionState != ConnectionState.done)
          const LinearProgressIndicator(semanticsLabel: 'Kitaplar okunuyor')
        else if (snapshot.hasError) ...[
          const MessagePanel(
            message: 'Cihazdaki kitap kayıtları okunamadı.',
            isError: true,
          ),
          TextButton(
            onPressed: widget.onReload,
            child: const Text('Tekrar dene'),
          ),
        ] else if (snapshot.data!.isEmpty) ...[
          const MessagePanel(
            message: 'Bu cihazda kayıtlı kitap yok.',
            icon: Icons.menu_book_outlined,
          ),
          TextButton(onPressed: widget.onAdd, child: const Text('Kitap ekle')),
        ] else ...[
          if (!snapshot.data!.any(
            (book) => _searchKey(book.title).contains(_searchKey(_query)),
          ))
            const MessagePanel(
              message:
                  'Aramana uygun kitap bulunamadı. Kitap adını değiştirerek tekrar dene.',
              icon: Icons.search_off,
            ),
          for (final book in snapshot.data!.where(
            (book) => _searchKey(book.title).contains(_searchKey(_query)),
          ))
            _LibraryBookCard(
              key: ValueKey(book.id),
              book: book,
              service: widget.service,
              cache: _detailsCache,
              onOpen: () => Navigator.of(context).push(
                MaterialPageRoute<void>(
                  builder: (_) => BookDetailsScreen(
                    book: book,
                    service: widget.service,
                    initialDetails: _detailsCache.putIfAbsent(
                      book.id,
                      () => widget.service.getDetails(book.id),
                    ),
                    onDelete: widget.onDelete,
                  ),
                ),
              ),
            ),
        ],
        if (snapshot.connectionState == ConnectionState.done &&
            !snapshot.hasError) ...[
          if (_syncError case final message?) ...[
            const SizedBox(height: 12),
            MessagePanel(message: message, isError: true),
          ],
          const SizedBox(height: 12),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              OutlinedButton.icon(
                onPressed: () => Navigator.of(context).push(
                  MaterialPageRoute<void>(
                    builder: (_) => RestoreBookScreen(
                      service: widget.service,
                      onSaved: widget.onSaved,
                    ),
                  ),
                ),
                icon: const Icon(Icons.link),
                label: const Text('Mevcut kitabı bağla'),
              ),
              if (widget.onSyncServer != null)
                OutlinedButton.icon(
                  onPressed: _syncing ? null : _sync,
                  icon: const Icon(Icons.sync),
                  label: Text(
                    _syncing ? 'Eşitleniyor…' : 'Sunucudaki kitapları getir',
                  ),
                ),
            ],
          ),
        ],
      ],
    ),
  );
}

class _LibraryBookCard extends StatefulWidget {
  const _LibraryBookCard({
    super.key,
    required this.book,
    required this.service,
    required this.onOpen,
    required this.cache,
  });
  final SavedBook book;
  final DocumentService service;
  final VoidCallback onOpen;
  final Map<String, Future<BookDetails>> cache;
  @override
  State<_LibraryBookCard> createState() => _LibraryBookCardState();
}

class _LibraryBookCardState extends State<_LibraryBookCard> {
  late Future<BookDetails>? _details = widget.cache[widget.book.id];

  @override
  Widget build(BuildContext context) => Card.outlined(
    child: Padding(
      padding: const EdgeInsets.all(8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          ListTile(
            leading: Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Theme.of(context).colorScheme.primaryContainer,
                borderRadius: BorderRadius.circular(14),
              ),
              child: Icon(
                Icons.menu_book_outlined,
                color: Theme.of(context).colorScheme.onPrimaryContainer,
              ),
            ),
            title: Text(
              widget.book.title,
              style: Theme.of(context).textTheme.titleMedium,
            ),
            trailing: const Icon(Icons.chevron_right),
            onTap: widget.onOpen,
          ),
          if (_details == null)
            TextButton.icon(
              onPressed: () => setState(() {
                _details = widget.cache.putIfAbsent(
                  widget.book.id,
                  () => widget.service.getDetails(widget.book.id),
                );
              }),
              icon: const Icon(Icons.info_outline, size: 18),
              label: const Text('Sayfa ve OCR bilgilerini göster'),
            )
          else
            FutureBuilder<BookDetails>(
              future: _details,
              builder: (context, snapshot) => Padding(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
                child: snapshot.connectionState != ConnectionState.done
                    ? const LinearProgressIndicator(
                        semanticsLabel: 'Kitap bilgileri yükleniyor',
                      )
                    : snapshot.hasError
                    ? TextButton(
                        onPressed: () => setState(() {
                          _details = widget.service.getDetails(widget.book.id);
                          widget.cache[widget.book.id] = _details!;
                        }),
                        child: const Text('Bilgiler alınamadı. Tekrar dene'),
                      )
                    : Text(
                        '${snapshot.data!.pages.length} sayfa · ${snapshot.data!.profile.label} · PSM ${snapshot.data!.psm}',
                      ),
              ),
            ),
        ],
      ),
    ),
  );
}
