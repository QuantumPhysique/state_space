import 'arguments.dart';

/// A factor on one component's process noise over a span of time.
///
/// Inside the span the component's driving noise has [factor] times the
/// variance its parameters give, so a trend can follow a change there and
/// stay stiff elsewhere, with one model and one curve. The factor scales how
/// far the states may move, never where they go: that is left to the data.
///
/// ```dart
/// StructuralModel(
///   [LocalLinearTrend(processVariance: 1e-4)],
///   noiseScales: [NoiseScale(component: 0, from: 120, to: 150, factor: 4)],
/// );
/// ```
///
/// {@category Choosing a model}
final class NoiseScale {
  /// Multiplies the process noise of the model's component at position
  /// [component] by [factor] from [from] to [to].
  ///
  /// [from] must be finite and before [to]; a span with
  /// `to: double.infinity` reaches into every forecast. [factor] must be
  /// finite and positive. Throws [ArgumentError] otherwise.
  NoiseScale({
    required this.component,
    required this.from,
    required this.to,
    required this.factor,
  }) {
    if (component < 0) {
      throw ArgumentError.value(component, 'component', 'must not be negative');
    }
    if (!from.isFinite) {
      throw ArgumentError.value(from, 'from', 'must be finite');
    }
    if (!(from < to)) {
      throw ArgumentError('from ($from) must be before to ($to)');
    }
    checkPositive(factor, 'factor');
  }

  /// Position of the scaled component in [StructuralModel.components].
  final int component;

  /// Start of the span, in the time unit of the observations.
  final double from;

  /// End of the span.
  final double to;

  /// What the component's process-noise variance is multiplied by inside the
  /// span. A factor of 4 doubles the standard deviation of its driving noise.
  final double factor;

  @override
  bool operator ==(Object other) =>
      other is NoiseScale &&
      other.component == component &&
      other.from == from &&
      other.to == to &&
      other.factor == factor;

  @override
  int get hashCode => Object.hash(component, from, to, factor);

  @override
  String toString() =>
      'NoiseScale(component: $component, from: $from, to: $to, '
      'factor: $factor)';
}
