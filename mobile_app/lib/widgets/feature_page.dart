import 'package:flutter/material.dart';

import 'page_content.dart';

class FeaturePage extends StatelessWidget {
  const FeaturePage({
    super.key,
    required this.icon,
    required this.title,
    required this.description,
    this.control,
  });

  final IconData icon;
  final String title;
  final String description;
  final Widget? control;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return PageContent(
      children: [
        Card.outlined(
          margin: EdgeInsets.zero,
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(icon, size: 36, color: theme.colorScheme.primary),
                const SizedBox(height: 16),
                Text(title, style: theme.textTheme.headlineSmall),
                const SizedBox(height: 8),
                Text(description, style: theme.textTheme.bodyMedium),
                if (control != null) ...[const SizedBox(height: 20), control!],
              ],
            ),
          ),
        ),
      ],
    );
  }
}
