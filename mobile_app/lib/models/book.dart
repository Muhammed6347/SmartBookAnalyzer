enum OcrProfile {
  baseline('Varsayılan'),
  singleColumnGray('Tek sütun, gri tonlama'),
  autoQuality('Otomatik kalite');

  const OcrProfile(this.label);
  final String label;
  String get value => switch (this) {
    OcrProfile.baseline => 'baseline',
    OcrProfile.singleColumnGray => 'single_column_gray',
    OcrProfile.autoQuality => 'auto_quality',
  };
}

class SavedBook {
  const SavedBook({required this.id, required this.title});

  factory SavedBook.fromJson(Map<String, dynamic> json) {
    final id = json['document_id'];
    final title = json['title'];
    if (id is! String ||
        !isValidId(id) ||
        title is! String ||
        title.trim().isEmpty) {
      throw const FormatException('Invalid document record');
    }
    return SavedBook(id: id, title: title);
  }

  static final _uuid = RegExp(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
    caseSensitive: false,
  );

  static bool isValidId(String id) => id.length == 36 && _uuid.hasMatch(id);

  final String id;
  final String title;

  Map<String, String> toJson() => {'document_id': id, 'title': title};
}

class BookPage {
  const BookPage(
    this.number,
    this.perspectiveCorrected, {
    this.ocrVariant,
    this.ocrConfidence,
  });

  final int number;
  final bool perspectiveCorrected;
  final String? ocrVariant;
  final double? ocrConfidence;
}

class BookDetails {
  const BookDetails(
    this.book,
    this.profile,
    this.psm,
    this.pages, {
    this.ocrStrategy,
    this.embedder,
  });

  factory BookDetails.fromJson(Map<String, dynamic> json) {
    final result = SavedBook.fromJson(json);
    final profile = json['ocr_profile'] ?? 'baseline';
    final psm = json['ocr_psm'];
    final pages = json['pages'];
    final strategy = json['ocr_strategy'];
    final embedder = json['embedder'];
    if (profile is! String || psm is! int || pages is! List) {
      throw const FormatException('Invalid document details');
    }
    return BookDetails(
      result,
      OcrProfile.values.firstWhere(
        (item) => item.value == profile,
        orElse: () => throw const FormatException('Unknown OCR profile'),
      ),
      psm,
      pages
          .map((page) {
            if (page is! Map<String, dynamic> ||
                page['page'] is! int ||
                page['perspective_corrected'] is! bool) {
              throw const FormatException('Invalid page');
            }
            final conf = page['ocr_confidence'];
            return BookPage(
              page['page'] as int,
              page['perspective_corrected'] as bool,
              ocrVariant: page['ocr_variant'] as String?,
              ocrConfidence: conf is num ? conf.toDouble() : null,
            );
          })
          .toList(growable: false),
      ocrStrategy: strategy is String ? strategy : null,
      embedder: embedder is String ? embedder : null,
    );
  }

  final SavedBook book;
  final OcrProfile profile;
  final int psm;
  final List<BookPage> pages;
  final String? ocrStrategy;
  final String? embedder;
}
