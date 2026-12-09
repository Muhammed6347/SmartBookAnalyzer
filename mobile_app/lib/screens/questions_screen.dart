import 'package:flutter/material.dart';

import '../models/book.dart';
import '../models/book_answer.dart';
import '../services/document_service.dart';
import '../widgets/page_content.dart';
import '../widgets/reading_components.dart';

class QuestionsScreen extends StatefulWidget {
  const QuestionsScreen({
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
  State<QuestionsScreen> createState() => _QuestionsScreenState();
}

class _QuestionsScreenState extends State<QuestionsScreen> {
  final _question = TextEditingController();
  String? _selectedId;
  bool _grounded = false;
  bool _loading = false;
  BookAnswer? _answer;
  String? _error;

  @override
  void dispose() {
    _question.dispose();
    super.dispose();
  }

  Future<void> _ask(String? id) async {
    final question = _question.text.trim();
    if (_loading ||
        id == null ||
        question.isEmpty ||
        question.runes.length > DocumentService.maxQuestionLength) {
      return;
    }

    FocusScope.of(context).unfocus();
    setState(() {
      _loading = true;
      _answer = null;
      _error = null;
    });
    try {
      final answer = _grounded
          ? await widget.service.askWithStrategy(id, question, grounded: true)
          : await widget.service.ask(id, question);
      if (mounted) setState(() => _answer = answer);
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
      final selected = books.any((book) => book.id == _selectedId)
          ? _selectedId
          : null;
      final answer = _answer;
      final theme = Theme.of(context);
      final question = _question.text.trim();
      final canAsk =
          !_loading &&
          selected != null &&
          question.isNotEmpty &&
          question.runes.length <= DocumentService.maxQuestionLength;
      return PageContent(
        children: [
          const PageHeading(
            title: 'Kaynaklı soru-cevap',
            description:
                'Kitabını seç ve sorunu yaz. Cevabı dayandığı sayfalarla birlikte incele.',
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
              message: 'Soru sormak için önce bir kitap yükleyin.',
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
                              ? '${book.title} · ${book.id.substring(0, 8)}'
                              : book.title,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                  ],
                  onChanged: _loading
                      ? null
                      : (id) => setState(() {
                          _selectedId = id;
                          _answer = null;
                          _error = null;
                        }),
                ),
              ),
            ),
            const SizedBox(height: 16),
            TextField(
              controller: _question,
              enabled: !_loading,
              minLines: 2,
              maxLines: 5,
              maxLength: DocumentService.maxQuestionLength,
              textCapitalization: TextCapitalization.sentences,
              onChanged: (_) => setState(() {
                _answer = null;
                _error = null;
              }),
              decoration: const InputDecoration(
                labelText: 'Sorunuz',
                border: OutlineInputBorder(),
              ),
            ),
            SwitchListTile.adaptive(
              contentPadding: EdgeInsets.zero,
              title: const Text('Doğal ve kaynak doğrulamalı yanıt'),
              subtitle: const Text(
                'Cevabı sentezler ve kanıtlarla bağımsız olarak denetler.',
              ),
              value: _grounded,
              onChanged: _loading
                  ? null
                  : (value) => setState(() {
                      _grounded = value;
                      _answer = null;
                      _error = null;
                    }),
            ),
            const SizedBox(height: 8),
            FilledButton.icon(
              onPressed: canAsk ? () => _ask(selected) : null,
              icon: const Icon(Icons.send_outlined),
              label: const Text('Soruyu gönder'),
            ),
            if (_loading) ...[
              const SizedBox(height: 16),
              const LinearProgressIndicator(
                semanticsLabel: 'Kaynaklar inceleniyor',
              ),
              const Text('Kaynaklar inceleniyor…'),
            ],
            if (_error case final message?) ...[
              const SizedBox(height: 16),
              MessagePanel(message: message, isError: true),
            ],
            if (answer != null) ...[
              const SizedBox(height: 24),
              Text('Yanıt', style: theme.textTheme.titleLarge),
              Align(
                alignment: Alignment.centerLeft,
                child: CopyTextButton(
                  label: 'Cevabı kopyala',
                  successMessage: 'Cevap panoya kopyalandı.',
                  text: answer.citations.isEmpty
                      ? 'Kaynaklarda bu soruyu yanıtlamak için yeterli bilgi yok.'
                      : [
                          answer.text,
                          ...answer.citations.map(
                            (citation) =>
                                '[${citation.source}, Sayfa ${citation.page}] ${citation.quote}',
                          ),
                        ].join('\n\n'),
                ),
              ),
              const SizedBox(height: 8),
              Card.filled(
                child: Padding(
                  padding: const EdgeInsets.all(20),
                  child: SelectableText(
                    answer.citations.isEmpty
                        ? 'Kaynaklarda bu soruyu yanıtlamak için yeterli bilgi yok.'
                        : answer.text,
                    style: theme.textTheme.bodyLarge,
                  ),
                ),
              ),
              if (answer.citations.isNotEmpty) ...[
                const SizedBox(height: 20),
                Text('Kaynak sayfalar', style: theme.textTheme.titleMedium),
                const SizedBox(height: 8),
                for (final citation in answer.citations)
                  SourceCard(
                    source: citation.source,
                    page: citation.page,
                    text: citation.quote,
                  ),
              ],
            ],
          ],
        ],
      );
    },
  );
}
