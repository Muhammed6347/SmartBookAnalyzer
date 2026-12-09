import 'package:flutter/material.dart';

import 'models/book.dart';
import 'app_theme.dart';
import 'screens/feature_screens.dart';
import 'screens/home_screen.dart';
import 'services/health_service.dart';
import 'services/book_store.dart';
import 'services/document_service.dart';
import 'services/page_picker.dart';

const _title = 'Akıllı Kitap Analiz';

class BookAnalyzerApp extends StatefulWidget {
  const BookAnalyzerApp({
    super.key,
    this.healthService = const HealthService(),
    this.documentService = const DocumentService(),
    this.bookStore = const BookStore(),
    this.pagePicker = const PagePicker(),
  });

  final HealthService healthService;
  final DocumentService documentService;
  final BookStore bookStore;
  final PagePicker pagePicker;

  @override
  State<BookAnalyzerApp> createState() => _BookAnalyzerAppState();
}

class _BookAnalyzerAppState extends State<BookAnalyzerApp> {
  ThemeMode _themeMode = ThemeMode.system;

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: _title,
    debugShowCheckedModeBanner: false,
    theme: buildAppTheme(Brightness.light),
    darkTheme: buildAppTheme(Brightness.dark),
    themeMode: _themeMode,
    home: _NavigationShell(
      healthService: widget.healthService,
      documentService: widget.documentService,
      bookStore: widget.bookStore,
      pagePicker: widget.pagePicker,
      onThemeChanged: (isDark) => setState(() {
        _themeMode = isDark ? ThemeMode.dark : ThemeMode.light;
      }),
    ),
  );
}

class _NavigationShell extends StatefulWidget {
  const _NavigationShell({
    required this.healthService,
    required this.documentService,
    required this.bookStore,
    required this.pagePicker,
    required this.onThemeChanged,
  });

  final HealthService healthService;
  final DocumentService documentService;
  final BookStore bookStore;
  final PagePicker pagePicker;
  final ValueChanged<bool> onThemeChanged;

  @override
  State<_NavigationShell> createState() => _NavigationShellState();
}

class _NavigationShellState extends State<_NavigationShell> {
  int _selected = 0;
  late Future<List<SavedBook>> _books = widget.bookStore.load();

  Future<void> _saveBook(SavedBook book) async {
    final books = await widget.bookStore.save(book);
    if (!mounted) return;
    setState(() {
      _books = Future.value(books);
      _selected = 1;
    });
    ScaffoldMessenger.of(
      context,
    ).showSnackBar(const SnackBar(content: Text('Kitap kaydedildi.')));
  }

  Future<void> _syncServerBooks() async {
    final serverBooks = await widget.documentService.listDocuments();
    final books = await widget.bookStore.replaceAll(serverBooks);
    if (!mounted) return;
    setState(() {
      _books = Future.value(books);
    });
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('${books.length} kitap sunucudan eşitlendi.'),
      ),
    );
  }

  Future<void> _deleteBook(SavedBook book) async {
    await widget.documentService.deleteDocument(book.id);
    final books = await widget.bookStore.remove(book.id);
    if (!mounted) return;
    setState(() {
      _books = Future.value(books);
    });
    ScaffoldMessenger.of(
      context,
    ).showSnackBar(const SnackBar(content: Text('Kitap silindi.')));
  }

  static const _destinations = [
    NavigationDestination(
      icon: Icon(Icons.home_outlined),
      selectedIcon: Icon(Icons.home),
      label: 'Ana sayfa',
    ),
    NavigationDestination(
      icon: Icon(Icons.menu_book_outlined),
      selectedIcon: Icon(Icons.menu_book),
      label: 'Kitaplarım',
    ),
    NavigationDestination(
      icon: Icon(Icons.add_circle_outline),
      selectedIcon: Icon(Icons.add_circle),
      label: 'Kitap Ekle',
    ),
    NavigationDestination(
      icon: Icon(Icons.forum_outlined),
      selectedIcon: Icon(Icons.forum),
      label: 'Soru-Cevap',
    ),
    NavigationDestination(
      icon: Icon(Icons.article_outlined),
      selectedIcon: Icon(Icons.article),
      label: 'Özetleme',
    ),
  ];

  void _navigate(int index) => setState(() => _selected = index);

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return Scaffold(
      appBar: AppBar(
        title: Text(_selected == 0 ? _title : _destinations[_selected].label),
        actions: [
          IconButton(
            tooltip: isDark ? 'Açık temaya geç' : 'Koyu temaya geç',
            icon: Icon(
              isDark ? Icons.light_mode_outlined : Icons.dark_mode_outlined,
            ),
            onPressed: () => widget.onThemeChanged(!isDark),
          ),
        ],
      ),
      body: SafeArea(
        bottom: false,
        child: IndexedStack(
          index: _selected,
          children: [
            HomeScreen(
              healthService: widget.healthService,
              onNavigate: _navigate,
            ),
            LibraryScreen(
              books: _books,
              service: widget.documentService,
              onReload: () => setState(() {
                _books = widget.bookStore.load();
              }),
              onAdd: () => _navigate(2),
              onSaved: _saveBook,
              onSyncServer: _syncServerBooks,
              onDelete: _deleteBook,
            ),
            AddBookScreen(
              service: widget.documentService,
              picker: widget.pagePicker,
              onSaved: _saveBook,
            ),
            QuestionsScreen(
              books: _books,
              service: widget.documentService,
              onAddBook: () => _navigate(2),
              onReloadBooks: () => setState(() {
                _books = widget.bookStore.load();
              }),
            ),
            SummaryScreen(
              books: _books,
              service: widget.documentService,
              onAddBook: () => _navigate(2),
              onReloadBooks: () => setState(() {
                _books = widget.bookStore.load();
              }),
            ),
          ],
        ),
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _selected,
        destinations: _destinations,
        onDestinationSelected: _navigate,
      ),
    );
  }
}
