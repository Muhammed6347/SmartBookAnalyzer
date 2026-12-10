import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

import '../models/book.dart';
import '../services/document_service.dart';
import '../services/page_picker.dart';
import '../widgets/page_content.dart';
import '../widgets/page_preview.dart';
import '../widgets/reading_components.dart';

class AddBookScreen extends StatefulWidget {
  const AddBookScreen({
    super.key,
    required this.service,
    required this.onSaved,
    this.picker = const PagePicker(),
  });

  final DocumentService service;
  final Future<void> Function(SavedBook) onSaved;
  final PagePicker picker;

  @override
  State<AddBookScreen> createState() => _AddBookScreenState();
}

class _AddBookScreenState extends State<AddBookScreen> {
  final _form = GlobalKey<FormState>();
  final _title = TextEditingController();
  final List<XFile> _pages = [];
  OcrProfile _profile = OcrProfile.autoQuality;
  bool _picking = true;
  bool _uploading = false;
  SavedBook? _pending;
  String? _message;

  bool get _editable => !_uploading && !_picking && _pending == null;

  @override
  void initState() {
    super.initState();
    _pick(recover: true);
  }

  @override
  void dispose() {
    _title.dispose();
    super.dispose();
  }

  Future<void> _pick({bool camera = false, bool recover = false}) async {
    final limit = DocumentService.maxPages - _pages.length;
    if (limit == 0 || (!recover && !_editable)) return;
    if (!recover) {
      setState(() {
        _picking = true;
        _message = null;
      });
    }
    try {
      final photos = recover
          ? await widget.picker.recover()
          : await widget.picker.pick(camera: camera, limit: limit);
      if (!mounted) return;
      setState(() {
        _pages.addAll(photos.take(limit));
        if (photos.length > limit) _message = 'En çok 10 sayfa eklenebilir.';
      });
    } on PlatformException catch (error) {
      if (mounted) {
        setState(
          () => _message = error.code.contains('access')
              ? 'Fotoğraf erişim izni verilmedi. Uygulama izinlerini kontrol edin.'
              : 'Kamera veya galeri açılamadı. Tekrar deneyin.',
        );
      }
    } on MissingPluginException {
      if (mounted) {
        setState(() => _message = 'Bu cihazda fotoğraf seçici kullanılamıyor.');
      }
    } finally {
      if (mounted) setState(() => _picking = false);
    }
  }

  void _move(int index, int offset) => setState(() {
    final page = _pages.removeAt(index);
    _pages.insert(index + offset, page);
  });

  Future<void> _upload() async {
    if (_uploading || _picking) return;
    if (_pending == null) {
      if (!_form.currentState!.validate()) return;
      if (_pages.isEmpty) {
        setState(() => _message = 'En az bir sayfa seçin.');
        return;
      }
    }
    setState(() {
      _uploading = true;
      _message = null;
    });
    try {
      final book =
          _pending ??
          await widget.service.upload(_title.text, List.of(_pages), _profile);
      _pending = book;
      await widget.onSaved(book);
      if (mounted) {
        _title.clear();
        setState(() {
          _pages.clear();
          _pending = null;
        });
      }
    } on DocumentException catch (error) {
      if (mounted) setState(() => _message = error.message);
    } on Exception {
      if (mounted) {
        setState(
          () => _message = 'Kitap bilgisi kaydedilemedi. Tekrar deneyin.',
        );
      }
    } on StateError {
      if (mounted) {
        setState(
          () => _message = 'Kitap bilgisi kaydedilemedi. Tekrar deneyin.',
        );
      }
    } finally {
      if (mounted) setState(() => _uploading = false);
    }
  }

  @override
  Widget build(BuildContext context) => Form(
    key: _form,
    child: PageContent(
      children: [
        const PageHeading(
          title: 'Sayfalarını kitaba dönüştür',
          description:
              'Kitaba bir ad ver, sayfaları okuma sırasıyla ekle ve yükle.',
        ),
        TextFormField(
          controller: _title,
          enabled: _editable,
          maxLength: 200,
          textCapitalization: TextCapitalization.sentences,
          decoration: const InputDecoration(
            labelText: 'Kitap adı',
            border: OutlineInputBorder(),
          ),
          validator: (value) => value == null || value.trim().isEmpty
              ? 'Kitap adını girin.'
              : null,
        ),
        const SizedBox(height: 12),
        DropdownButtonFormField<OcrProfile>(
          isExpanded: true,
          initialValue: _profile,
          decoration: const InputDecoration(
            labelText: 'OCR profili',
            border: OutlineInputBorder(),
          ),
          items: [
            for (final profile in OcrProfile.values)
              DropdownMenuItem(value: profile, child: Text(profile.label)),
          ],
          onChanged: _editable
              ? (profile) => setState(() => _profile = profile!)
              : null,
        ),
        const SizedBox(height: 8),
        Text(
          switch (_profile) {
            OcrProfile.baseline =>
              'Standart OCR: sayfa düzeni otomatik değerlendirilir (PSM 3).',
            OcrProfile.singleColumnGray =>
              'Tek sütunlu kitap sayfaları için gri tonlama kullanılır (PSM 6).',
            OcrProfile.autoQuality =>
              'Otomatik kalite: gölge, bulanıklık ve eğikliğe göre en net OCR çıktısı seçilir.',
          },
          style: Theme.of(context).textTheme.bodySmall,
        ),
        const SizedBox(height: 16),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: [
            OutlinedButton.icon(
              onPressed: _editable && _pages.length < DocumentService.maxPages
                  ? () => _pick(camera: true)
                  : null,
              icon: const Icon(Icons.photo_camera_outlined),
              label: const Text('Kamera'),
            ),
            OutlinedButton.icon(
              onPressed: _editable && _pages.length < DocumentService.maxPages
                  ? () => _pick()
                  : null,
              icon: const Icon(Icons.photo_library_outlined),
              label: const Text('Galeri'),
            ),
          ],
        ),
        const SizedBox(height: 16),
        Text(
          'Sayfalar (${_pages.length}/${DocumentService.maxPages})',
          style: Theme.of(context).textTheme.titleMedium,
        ),
        if (_pages.isEmpty) ...[
          const SizedBox(height: 12),
          const MessagePanel(
            message:
                'Henüz sayfa seçilmedi. JPG veya PNG fotoğraflar ekleyebilirsin.',
            icon: Icons.photo_library_outlined,
          ),
        ],
        for (final (index, page) in _pages.indexed)
          PagePreview(
            page: page,
            index: index,
            onUp: _editable && index > 0 ? () => _move(index, -1) : null,
            onDown: _editable && index + 1 < _pages.length
                ? () => _move(index, 1)
                : null,
            onRemove: _editable
                ? () => setState(() => _pages.removeAt(index))
                : null,
          ),
        const SizedBox(height: 16),
        if (_message case final message?) ...[
          MessagePanel(message: message, isError: true),
          const SizedBox(height: 12),
        ],
        if (_uploading) ...[
          const LinearProgressIndicator(semanticsLabel: 'Kitap işleniyor'),
          const SizedBox(height: 8),
          const Text('Kitap yükleniyor ve sayfalar işleniyor…'),
        ],
        FilledButton(
          onPressed: !_uploading && !_picking ? _upload : null,
          child: Text(_pending == null ? 'Kitabı yükle' : 'Kaydı tekrar dene'),
        ),
      ],
    ),
  );
}
