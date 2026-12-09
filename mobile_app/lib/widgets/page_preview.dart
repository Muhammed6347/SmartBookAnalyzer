import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

class PagePreview extends StatelessWidget {
  const PagePreview({
    super.key,
    required this.page,
    required this.index,
    this.onUp,
    this.onDown,
    this.onRemove,
  });

  final XFile page;
  final int index;
  final VoidCallback? onUp;
  final VoidCallback? onDown;
  final VoidCallback? onRemove;

  @override
  Widget build(BuildContext context) => Card.outlined(
    child: Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(8),
                child: Image.file(
                  File(page.path),
                  semanticLabel: 'Sayfa ${index + 1} önizlemesi',
                  width: 48,
                  height: 48,
                  cacheWidth: 144,
                  fit: BoxFit.cover,
                  errorBuilder: (_, _, _) =>
                      const Icon(Icons.broken_image_outlined),
                ),
              ),
              const SizedBox(width: 16),
              Expanded(
                child: Text(
                  'Sayfa ${index + 1}',
                  style: Theme.of(context).textTheme.titleMedium,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Wrap(
            alignment: WrapAlignment.end,
            children: [
              IconButton(
                tooltip: 'Yukarı taşı',
                onPressed: onUp,
                icon: const Icon(Icons.arrow_upward),
              ),
              IconButton(
                tooltip: 'Aşağı taşı',
                onPressed: onDown,
                icon: const Icon(Icons.arrow_downward),
              ),
              IconButton(
                tooltip: 'Sayfayı kaldır',
                onPressed: onRemove,
                icon: const Icon(Icons.close),
              ),
            ],
          ),
        ],
      ),
    ),
  );
}
