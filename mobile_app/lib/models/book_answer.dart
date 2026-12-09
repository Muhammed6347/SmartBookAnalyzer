class BookCitation {
  const BookCitation(this.source, this.page, this.quote);

  factory BookCitation.fromJson(Object? value) {
    if (value is! Map<String, dynamic>) {
      throw const FormatException('Invalid citation');
    }
    final source = value['source'];
    final page = value['page'];
    final quote = value['quote'];
    if (source is! String ||
        source.trim().isEmpty ||
        page is! int ||
        page < 1 ||
        quote is! String ||
        quote.trim().isEmpty) {
      throw const FormatException('Invalid citation');
    }
    return BookCitation(source, page, quote);
  }

  final String source;
  final int page;
  final String quote;
}

class BookAnswer {
  const BookAnswer(this.text, this.citations);

  factory BookAnswer.fromJson(Map<String, dynamic> json) {
    final answer = json['answer'];
    final citations = json['citations'];
    if (answer is! String || answer.trim().isEmpty || citations is! List) {
      throw const FormatException('Invalid answer');
    }
    return BookAnswer(
      answer,
      List.unmodifiable(citations.map(BookCitation.fromJson)),
    );
  }

  final String text;
  final List<BookCitation> citations;
}
