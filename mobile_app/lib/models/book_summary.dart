enum SummaryMode {
  short('Kısa'),
  detailed('Ayrıntılı');

  const SummaryMode(this.label);
  final String label;
}

enum SummaryStrategy {
  extractive('Alıntı seçimi'),
  grounded('Kaynaklı doğal özet');

  const SummaryStrategy(this.label);
  final String label;
}

class SummaryExcerpt {
  const SummaryExcerpt(this.source, this.page, this.text);

  factory SummaryExcerpt.fromJson(Map<String, dynamic> json) {
    final page = json['page'];
    if (page is! int || page < 1) throw const FormatException('Invalid page');
    return SummaryExcerpt(_text(json['source']), page, _text(json['text']));
  }

  final String source;
  final int page;
  final String text;
}

class ChapterSummary {
  const ChapterSummary(
    this.title,
    this.excerpts, {
    this.summaryText,
    this.summaryKind,
  });

  factory ChapterSummary.fromJson(Map<String, dynamic> json) {
    final summaryText = json['summary_text'];
    final summaryKind = json['summary_kind'];
    return ChapterSummary(
      _text(json['title']),
      _items(json['excerpts'], SummaryExcerpt.fromJson),
      summaryText: summaryText is String && summaryText.trim().isNotEmpty
          ? summaryText
          : null,
      summaryKind: summaryKind is String ? summaryKind : null,
    );
  }

  final String title;
  final List<SummaryExcerpt> excerpts;
  final String? summaryText;
  final String? summaryKind;
}

class BookSummary {
  const BookSummary(
    this.title,
    this.mode,
    this.chapters,
    this.excerpts, {
    this.discardedExcerpts,
    this.strategy,
    this.summaryText,
    this.fallback,
  });

  factory BookSummary.fromJson(Map<String, dynamic> json) {
    final discarded = json['discarded_excerpts'];
    if (discarded != null && (discarded is! int || discarded < 0)) {
      throw const FormatException('Invalid discarded excerpt count');
    }
    final strategy = json['strategy'];
    final summaryText = json['summary_text'];
    final fallback = json['fallback'];
    return BookSummary(
      _text(json['title']),
      SummaryMode.values.firstWhere(
        (mode) => mode.name == json['mode'],
        orElse: () => throw const FormatException('Unknown summary mode'),
      ),
      _items(json['chapters'], ChapterSummary.fromJson),
      _items(json['excerpts'], SummaryExcerpt.fromJson),
      discardedExcerpts: discarded as int?,
      strategy: strategy is String ? strategy : null,
      summaryText: summaryText is String && summaryText.trim().isNotEmpty
          ? summaryText
          : null,
      fallback: fallback is bool ? fallback : null,
    );
  }

  final String title;
  final SummaryMode mode;
  final List<ChapterSummary> chapters;
  final List<SummaryExcerpt> excerpts;
  final int? discardedExcerpts;
  final String? strategy;
  final String? summaryText;
  final bool? fallback;
}

String _text(Object? value) {
  if (value is! String || value.trim().isEmpty) {
    throw const FormatException('Missing summary text');
  }
  return value;
}

List<T> _items<T>(Object? value, T Function(Map<String, dynamic>) decode) {
  if (value is! List) throw const FormatException('Invalid summary list');
  return List.unmodifiable(
    value.map((item) {
      if (item is! Map<String, dynamic>) {
        throw const FormatException('Invalid summary item');
      }
      return decode(item);
    }),
  );
}
