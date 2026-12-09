import 'package:flutter/material.dart';

import '../models/book.dart';
import '../models/book_summary.dart';
import '../services/document_service.dart';
import '../widgets/page_content.dart';
import '../widgets/reading_components.dart';

class SummaryScreen extends StatefulWidget {
  const SummaryScreen({
    super.key,
    required this.books,
    required this.service,
    required this.onAddBook,
    required this.onReloadBooks,
  });

  final Future<List<SavedBook>> books;
  final DocumentService service;
  final VoidCallback onAddBook;
  final VoidCallback onReloadBooks;

  @override
  State<SummaryScreen> createState() => _SummaryScreenState();
}

class _SummaryScreenState extends State<SummaryScreen> {
  String? _selected;
  SummaryMode _mode = SummaryMode.short;
  bool _grounded = false;
  BookSummary? _summary;
  String? _error;
  bool _loading = false;

  Future<void> _generate(String? id) async {
    if (id == null || _loading) return;
    setState(() {
      _loading = true;
      _summary = null;
      _error = null;
    });
    try {
      final summary = _grounded
          ? await widget.service.summarizeWithStrategy(
              id,
              _mode,
              strategy: SummaryStrategy.grounded,
            )
          : await widget.service.summarize(id, _mode);
      if (mounted) setState(() => _summary = summary);
    } on DocumentException catch (error) {
      if (mounted) setState(() => _error = error.message);
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) => FutureBuilder<List<SavedBook>>(
    future: widget.books,
    builder: (context, snapshot) {
      final books = snapshot.data ?? const <SavedBook>[];
      final selected = books.any((book) => book.id == _selected)
          ? _selected
          : null;
      final summary = _summary;
      final theme = Theme.of(context);
      return PageContent(
        children: [
          const PageHeading(
            title: 'Kitap özeti',
            description:
                'Kitabın önemli kaynak alıntılarını kısa veya ayrıntılı olarak bir araya getir.',
          ),
          if (snapshot.connectionState != ConnectionState.done)
            const LinearProgressIndicator(semanticsLabel: 'Kitaplar yükleniyor')
          else if (snapshot.hasError) ...[
            const MessagePanel(
              message: 'Kitap kayıtları okunamadı.',
              isError: true,
            ),
            TextButton(
              onPressed: widget.onReloadBooks,
              child: const Text('Tekrar dene'),
            ),
          ] else if (books.isEmpty) ...[
            const MessagePanel(
              message: 'Özet oluşturmak için önce bir kitap yükleyin.',
              icon: Icons.menu_book_outlined,
            ),
            TextButton(
              onPressed: widget.onAddBook,
              child: const Text('Kitap ekle'),
            ),
          ] else ...[
            InputDecorator(
              decoration: const InputDecoration(
                labelText: 'Kitap',
                border: OutlineInputBorder(),
              ),
              child: DropdownButtonHideUnderline(
                child: DropdownButton<String>(
                  value: selected,
                  isExpanded: true,
                  hint: const Text('Kitap seçin'),
                  items: [
                    for (final book in books)
                      DropdownMenuItem(
                        value: book.id,
                        child: Text(
                          books
                                      .where((item) => item.title == book.title)
                                      .length >
                                  1
                              ? '${book.title} · ${book.id.split('-').first}'
                              : book.title,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                  ],
                  onChanged: _loading
                      ? null
                      : (id) => setState(() {
                          _selected = id;
                          _summary = null;
                          _error = null;
                        }),
                ),
              ),
            ),
            const SizedBox(height: 16),
            LayoutBuilder(
              builder: (context, constraints) {
                final stacked = MediaQuery.textScalerOf(context).scale(14) > 19;
                final width = stacked
                    ? constraints.maxWidth
                    : (constraints.maxWidth - 12) / 2;
                return Wrap(
                  spacing: 12,
                  runSpacing: 8,
                  children: [
                    for (final mode in SummaryMode.values)
                      SizedBox(
                        width: width,
                        child: ChoiceChip(
                          label: Text(mode.label, textAlign: TextAlign.center),
                          labelPadding: const EdgeInsets.symmetric(
                            vertical: 12,
                          ),
                          selected: _mode == mode,
                          showCheckmark: false,
                          selectedColor: theme.colorScheme.primary,
                          labelStyle: TextStyle(
                            color: _mode == mode
                                ? theme.colorScheme.onPrimary
                                : theme.colorScheme.onSurface,
                          ),
                          onSelected: _loading
                              ? null
                              : (_) => setState(() {
                                  _mode = mode;
                                  _summary = null;
                                  _error = null;
                                }),
                        ),
                      ),
                  ],
                );
              },
            ),
            const SizedBox(height: 8),
            SwitchListTile.adaptive(
              contentPadding: EdgeInsets.zero,
              title: const Text('Kaynaklı doğal özet'),
              subtitle: const Text(
                'Cümle sınırlarını koruyarak doğrulanmış akıcı genel özet üretir.',
              ),
              value: _grounded,
              onChanged: _loading
                  ? null
                  : (value) => setState(() {
                      _grounded = value;
                      _summary = null;
                      _error = null;
                    }),
            ),
            const SizedBox(height: 8),
            FilledButton.icon(
              onPressed: selected == null || _loading
                  ? null
                  : () => _generate(selected),
              icon: const Icon(Icons.auto_stories_outlined),
              label: const Text('Özet oluştur'),
            ),
            if (_loading) ...[
              const SizedBox(height: 16),
              const LinearProgressIndicator(
                semanticsLabel: 'Özet hazırlanıyor',
              ),
              const SizedBox(height: 8),
              const Text('Özet hazırlanıyor…'),
            ],
            if (_error case final message?) ...[
              const SizedBox(height: 12),
              MessagePanel(message: message, isError: true),
            ],
            if (summary != null && selected != null) ...[
              const SizedBox(height: 24),
              Text(summary.title, style: theme.textTheme.titleLarge),
              Align(
                alignment: Alignment.centerLeft,
                child: CopyTextButton(
                  label: 'Özeti kopyala',
                  successMessage: 'Özet panoya kopyalandı.',
                  text: _copyableSummary(summary),
                ),
              ),
              const SizedBox(height: 12),
              Text('Genel kitap özeti', style: theme.textTheme.titleMedium),
              if (summary.summaryText case final prose?) ...[
                const SizedBox(height: 8),
                Card.filled(
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: SelectableText(
                      prose,
                      style: theme.textTheme.bodyLarge,
                    ),
                  ),
                ),
                if (summary.fallback == true) ...[
                  const SizedBox(height: 8),
                  const MessagePanel(
                    message:
                        'Doğal özet doğrulamadan geçemediği için tam kaynak cümleleri gösteriliyor.',
                  ),
                ],
                const SizedBox(height: 8),
              ],
              if (summary.excerpts.isEmpty)
                const Text('Genel özet alıntısı bulunamadı.'),
              for (final excerpt in summary.excerpts) _ExcerptCard(excerpt),
              const SizedBox(height: 16),
              const Divider(height: 32),
              Text('Bölüm özetleri', style: theme.textTheme.titleMedium),
              if (summary.chapters.isEmpty)
                const Text('Bölüm özeti bulunamadı.'),
              for (final chapter in summary.chapters) ...[
                const SizedBox(height: 12),
                Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.surfaceContainer,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Text(
                    chapter.title,
                    style: theme.textTheme.titleMedium,
                  ),
                ),
                if (chapter.summaryText case final chapterProse?)
                  Padding(
                    padding: const EdgeInsets.only(top: 8, bottom: 4),
                    child: SelectableText(
                      chapterProse,
                      style: theme.textTheme.bodyMedium,
                    ),
                  ),
                for (final excerpt in chapter.excerpts) _ExcerptCard(excerpt),
              ],
              if ((summary.discardedExcerpts ?? 0) > 0)
                MessagePanel(
                  message:
                      'OCR kalite kontrolünde elenen alıntı: ${summary.discardedExcerpts}',
                ),
            ],
          ],
        ],
      );
    },
  );
}

String _copyableSummary(BookSummary summary) {
  final text = StringBuffer(
    '${summary.title}\n${summary.mode.label}\n\nGenel kitap özeti\n',
  );
  if (summary.summaryText case final prose?) {
    text.writeln('$prose\n');
  }
  void add(SummaryExcerpt excerpt) => text.writeln(
    '[${excerpt.source}, Sayfa ${excerpt.page}] ${excerpt.text}\n',
  );
  for (final excerpt in summary.excerpts) {
    add(excerpt);
  }
  text.writeln('Bölüm özetleri');
  for (final chapter in summary.chapters) {
    text.writeln(chapter.title);
    for (final excerpt in chapter.excerpts) {
      add(excerpt);
    }
  }
  return text.toString().trim();
}

class _ExcerptCard extends StatelessWidget {
  const _ExcerptCard(this.excerpt);

  final SummaryExcerpt excerpt;

  @override
  Widget build(BuildContext context) => SourceCard(
    source: excerpt.source,
    page: excerpt.page,
    text: excerpt.text,
  );
}
