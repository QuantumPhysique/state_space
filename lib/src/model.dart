import 'dart:math' as math;
import 'dart:typed_data';

import 'arguments.dart';
import 'component.dart';
import 'components/damped_linear_trend.dart';
import 'components/local_level.dart';
import 'components/local_linear_trend.dart';
import 'components/regression.dart';
import 'diagnostics.dart';
import 'engine/fast_path_2x2.dart';
import 'engine/kalman.dart';
import 'engine/layout.dart';
import 'engine/rts.dart';
import 'engine/scale.dart';
import 'engine/timeline.dart';
import 'exceptions.dart';
import 'initialization.dart';
import 'noise_scale.dart';
import 'observation.dart';
import 'parameter_spec.dart';
import 'result.dart';

/// An additive structural time-series model: a list of components plus
/// observation noise.
///
/// ```text
/// y(t) = sum_i H_i(t) x_i(t) + eps(t),   eps ~ N(0, measurementVariance)
/// ```
///
/// The model is immutable and cheap to copy, so exploring a likelihood surface
/// means building models rather than mutating one.
///
/// {@category Getting started}
/// {@category Choosing a model}
final class StructuralModel {
  /// A model whose signal is the sum of [components], in state order, observed
  /// with noise of variance [measurementVariance] per unit
  /// [Observation.relativeVariance].
  ///
  /// [components] must not be empty. Each component's [Component.parameters]
  /// must have [Component.parameterCount] entries and its
  /// [Component.diffuseStates] [Component.stateDim] entries; both are checked
  /// here.
  ///
  /// [noiseScales] multiply a component's process noise over spans of time.
  /// Each must name a component the model has, and two spans of one component
  /// must not overlap; they may meet.
  StructuralModel(
    List<Component> components, {
    this.measurementVariance = 1.0,
    this.initialization = const ExactDiffuse(),
    List<NoiseScale> noiseScales = const [],
  }) : components = List.unmodifiable(components),
       noiseScales = List.unmodifiable(_sorted(noiseScales)) {
    if (components.isEmpty) {
      throw ArgumentError.value(
        components,
        'components',
        'a model needs at least one component',
      );
    }
    checkPositive(measurementVariance, 'measurementVariance');
    for (var i = 0; i < components.length; i++) {
      final c = components[i];
      if (c.parameters.length != c.parameterCount) {
        throw ArgumentError.value(
          c,
          'components[$i]',
          'parameters has ${c.parameters.length} entries but parameterCount '
              'is ${c.parameterCount}',
        );
      }
      if (c.diffuseStates.length != c.stateDim) {
        throw ArgumentError.value(
          c,
          'components[$i]',
          'diffuseStates has ${c.diffuseStates.length} entries but stateDim '
              'is ${c.stateDim}',
        );
      }
    }
    for (var i = 0; i < this.noiseScales.length; i++) {
      final scale = this.noiseScales[i];
      if (scale.component >= components.length) {
        throw ArgumentError.value(
          scale,
          'noiseScales',
          'names component ${scale.component}, but the model has '
              '${components.length}',
        );
      }
      if (i == 0) continue;
      final previous = this.noiseScales[i - 1];
      if (previous.component == scale.component && scale.from < previous.to) {
        throw ArgumentError.value(
          noiseScales,
          'noiseScales',
          '$previous and $scale overlap',
        );
      }
    }
  }

  /// By component, then by start, so that equal sets of spans make equal
  /// models and overlapping spans sit next to each other.
  static List<NoiseScale> _sorted(List<NoiseScale> scales) => [...scales]
    ..sort(
      (a, b) => a.component != b.component
          ? a.component.compareTo(b.component)
          : a.from.compareTo(b.from),
    );

  /// A single [LocalLinearTrend]: a smooth curve whose slope wanders. The
  /// default choice for a trend through noisy readings.
  factory StructuralModel.localLinearTrend({
    required double processVariance,
    double measurementVariance = 1.0,
    Initialization initialization = const ExactDiffuse(),
  }) => StructuralModel(
    [LocalLinearTrend(processVariance: processVariance)],
    measurementVariance: measurementVariance,
    initialization: initialization,
  );

  /// A single [DampedLinearTrend]: a trend whose slope reverts to zero over
  /// [timeScale], so that it levels off across long gaps and in forecasts.
  factory StructuralModel.dampedLinearTrend({
    required double processVariance,
    required double timeScale,
    double measurementVariance = 1.0,
    Initialization initialization = const ExactDiffuse(),
  }) => StructuralModel(
    [DampedLinearTrend(processVariance: processVariance, timeScale: timeScale)],
    measurementVariance: measurementVariance,
    initialization: initialization,
  );

  /// A single [LocalLevel]: a level with no persistent direction.
  factory StructuralModel.localLevel({
    required double processVariance,
    double measurementVariance = 1.0,
    Initialization initialization = const ExactDiffuse(),
  }) => StructuralModel(
    [LocalLevel(processVariance: processVariance)],
    measurementVariance: measurementVariance,
    initialization: initialization,
  );

  /// The additive blocks of the model, in state order.
  final List<Component> components;

  /// Variance of the measurement noise for an observation of unit
  /// [Observation.relativeVariance].
  final double measurementVariance;

  /// Factors on the components' process noise over spans of time, sorted by
  /// component and then by start. Empty by default.
  ///
  /// [smooth], [filter], [forecast], [logLikelihood], [diagnose] and `fit` all
  /// see them, and the result stays exact: every step that crosses the end of
  /// a span is predicted in pieces, one on each side.
  final List<NoiseScale> noiseScales;

  /// How the prior on the first step's state is specified.
  ///
  /// Exact by default, in which case [smooth], [forecast], [logLikelihood]
  /// and [diagnose] throw [UnderdeterminedModelException] when the data cannot
  /// determine the flat directions. [ApproximateDiffuse] returns a very wide
  /// posterior instead; see its documentation for when that is sound.
  final Initialization initialization;

  /// Total number of states across all components.
  int get stateDim => components.fold(0, (n, c) => n + c.stateDim);

  /// How many flat directions the model integrates out, which is zero under
  /// [ApproximateDiffuse] and the number of diffuse states under
  /// [ExactDiffuse].
  ///
  /// Two models' [SmoothingResult.logMarginalLikelihood] values can only be
  /// compared when this matches. See [logLikelihood].
  int get diffuseDimension => initialization is ExactDiffuse
      ? diffuseStateIndices(components).length
      : 0;

  /// Total number of free parameters across all components.
  int get parameterCount => components.fold(0, (n, c) => n + c.parameterCount);

  /// What each entry of [parameters] is, concatenated in the same order.
  List<ParameterSpec> get parameterSpecs => [
    for (final component in components) ...component.parameterSpecs,
  ];

  /// The same, narrowed by what a series sampled every [resolution] time units
  /// can resolve. See [Component.parameterSpecsAt].
  List<ParameterSpec> parameterSpecsAt({required double resolution}) => [
    for (final component in components)
      ...component.parameterSpecsAt(resolution: resolution),
  ];

  /// The concatenated unconstrained parameter vectors of every component.
  Float64List get parameters {
    final theta = Float64List(parameterCount);
    var at = 0;
    for (final component in components) {
      theta.setAll(at, component.parameters);
      at += component.parameterCount;
    }
    return theta;
  }

  /// A copy with [theta] distributed over the components in order.
  StructuralModel withParameters(Float64List theta) {
    if (theta.length != parameterCount) {
      throw ArgumentError.value(
        theta,
        'theta',
        'expected $parameterCount parameters, got ${theta.length}',
      );
    }
    final rebuilt = <Component>[];
    var at = 0;
    for (final component in components) {
      final slice = Float64List.sublistView(
        theta,
        at,
        at + component.parameterCount,
      );
      rebuilt.add(component.withParameters(slice));
      at += component.parameterCount;
    }
    return StructuralModel(
      rebuilt,
      measurementVariance: measurementVariance,
      initialization: initialization,
      noiseScales: noiseScales,
    );
  }

  /// A copy with a different [measurementVariance].
  StructuralModel withMeasurementVariance(double variance) => StructuralModel(
    components,
    measurementVariance: variance,
    initialization: initialization,
    noiseScales: noiseScales,
  );

  /// A copy whose ratios of every variance to the measurement variance are
  /// this model's, and whose scale is estimated from [observations].
  ///
  /// This is the model to use when the smoothing is chosen rather than
  /// estimated, for instance from a user setting: the stiffness of the curve
  /// is fixed by the ratios, and the noise level is the restricted maximum
  /// likelihood estimate given them, in closed form from one forward pass.
  ///
  /// [minimumMeasurementVariance], if given, is a floor on the estimate. On a
  /// short series the estimate comes from a handful of residuals and can be
  /// far too small, and a floor at a realistic spread keeps the band from
  /// collapsing.
  ///
  /// Only the variances are rescaled; a shape parameter such as a length
  /// scale or a period is kept as it is.
  ///
  /// Throws [UnderdeterminedModelException] when nothing is left to estimate
  /// a scale from: fewer observations than [diffuseDimension] plus one.
  StructuralModel withEstimatedScale(
    List<Observation> observations, {
    double? minimumMeasurementVariance,
  }) {
    final floor = minimumMeasurementVariance;
    if (floor != null) checkPositive(floor, 'minimumMeasurementVariance');
    final pass = _filter(
      Timeline.merge(observations, null),
      keepHistory: false,
    );
    if (!pass.hasResidualDegreesOfFreedom) {
      throw UnderdeterminedModelException(
        '${observations.length} '
        'observations leave nothing to estimate a noise level from once the '
        'model\'s flat directions are located',
      );
    }
    var variance = pass.profileMeasurementVariance;
    final tiny = scaleFloor(observations);
    if (!(variance > tiny)) variance = tiny;
    if (floor != null && variance < floor) variance = floor;
    final shift = math.log(variance / measurementVariance);
    final theta = parameters;
    final specs = parameterSpecs;
    for (var i = 0; i < theta.length; i++) {
      if (specs[i] is VarianceParameter) theta[i] += shift;
    }
    return withParameters(theta).withMeasurementVariance(variance);
  }

  /// Log marginal likelihood of [observations] under this model.
  ///
  /// One forward pass, no smoothing, nothing retained: `O(N)` time and `O(1)`
  /// memory beyond the input.
  ///
  /// Under [ExactDiffuse] this is the *restricted* likelihood: the flat
  /// directions have been integrated out against an improper prior. That makes
  /// it the right thing to maximise, and it makes it comparable only with
  /// models of the same [diffuseDimension]. Across different diffuse
  /// dimensions the offset between two of them depends on the units: writing
  /// a regression column in grams rather than kilograms shifts this number by
  /// `log 1000`, and changing the unit of [Observation.time] shifts it too.
  /// Use the fitted noise level, an out-of-sample error, or [diagnose] to
  /// choose between models whose diffuse structure differs.
  ///
  /// Throws [UnderdeterminedModelException] when the data cannot determine the
  /// model's flat directions (see [initialization]), [ArgumentError] for
  /// unsorted or non-finite input.
  double logLikelihood(List<Observation> observations) => _filter(
    Timeline.merge(observations, null),
    keepHistory: false,
  ).logLikelihood;

  /// What the one-step-ahead prediction errors say about this model on
  /// [observations].
  ///
  /// One forward pass, separate from [smooth], which does not compute
  /// residuals.
  ///
  /// Throws [UnderdeterminedModelException] when the data cannot determine the
  /// model's flat directions (see [initialization]), [ArgumentError] for
  /// unsorted or non-finite input.
  InnovationDiagnostics diagnose(List<Observation> observations) {
    final result = forwardPass(
      components,
      Timeline.merge(observations, null),
      measurementVariance: measurementVariance,
      initialization: initialization,
      noiseScales: noiseScales,
      keepResiduals: true,
    );
    return InnovationDiagnostics(
      times: result.residualTimes!,
      residuals: result.standardisedResiduals!,
    );
  }

  /// Posterior of the states given [observations], reported at the observation
  /// times or, if [grid] is given, at the grid times.
  ///
  /// Grid points are time steps with no observation attached, so output
  /// between measurements costs one more step in the same recursion; there is
  /// no interpolation and no gap filling.
  ///
  /// [grid] must be sorted ascending. Where a grid time coincides exactly with
  /// an observation time, the reported state is the one that includes that
  /// observation. A grid may extend past the data at either end, and the
  /// posterior variance widens accordingly.
  ///
  /// [signal], if given, names the components, by their position in
  /// [components], whose sum [SmoothingResult.mean] and
  /// [SmoothingResult.variance] report, with the covariances between them.
  /// By default the signal is every component. A component left out of it is
  /// left out of the credible and predictive bands as well, which add only
  /// [measurementVariance] to the signal's variance.
  ///
  /// Throws [UnderdeterminedModelException] when the data cannot determine the
  /// model's flat directions (see [initialization]), [ArgumentError] for
  /// unsorted or non-finite input, and for a [signal] that is empty or names a
  /// component the model does not have.
  SmoothingResult smooth(
    List<Observation> observations, {
    List<double>? grid,
    Set<int>? signal,
  }) {
    _checkSignal(signal);
    final timeline = Timeline.merge(observations, grid);
    final filtered = _filter(timeline, keepHistory: true);
    RtsSmoother(components, initialization: initialization)
      ..smoothInPlace(timeline, filtered)
      ..combineDiffuse(filtered, steps: _stepsWorthFolding(timeline));
    final moments = _moments(timeline, filtered, signal);
    return newSmoothingResult(
      coefficients: _coefficients(timeline, filtered, blockOffsets(components)),
      times: moments.times,
      mean: moments.mean,
      variance: moments.variance,
      trendIndex: _trendIndex(),
      logMarginalLikelihood: filtered.logLikelihood,
      measurementVariance: measurementVariance,
      componentMeans: moments.componentMeans,
      componentVariances: moments.componentVariances,
      componentSlopes: moments.slopes,
      componentSlopeVariances: moments.slopeVariances,
    );
  }

  /// What the model knew at each time: the moments given the [observations]
  /// up to it, reported at the observation times or, if [grid] is given, at
  /// the grid times.
  ///
  /// One forward pass and no backward pass. Where [smooth] lets a later
  /// reading revise an earlier estimate, this reports each estimate as it
  /// stood then, for backtests and for rules that act on the estimate of
  /// their day. At a grid time between two readings it is the forecast from
  /// the readings before. Under [ExactDiffuse] the model's flat directions
  /// are estimated at each time from the readings up to it; a time before
  /// they determine them gets a NaN mean and an infinite variance.
  ///
  /// [grid] and [signal] work as for [smooth].
  ///
  /// Throws [UnderdeterminedModelException] when the data cannot determine the
  /// model's flat directions (see [initialization]), [ArgumentError] for
  /// unsorted or non-finite input, and for a [signal] that is empty or names a
  /// component the model does not have.
  FilteringResult filter(
    List<Observation> observations, {
    List<double>? grid,
    Set<int>? signal,
  }) {
    _checkSignal(signal);
    final timeline = Timeline.merge(observations, grid);
    final filtered = KalmanFilter(
      components,
      measurementVariance: measurementVariance,
      initialization: initialization,
      noiseScales: noiseScales,
    ).run(timeline, keepHistory: true, conditionOnPast: true);
    final moments = _moments(timeline, filtered, signal);
    final undetermined = filtered.undetermined;
    if (undetermined != null) {
      final outputs = timeline.outputIndices;
      for (var k = 0; k < outputs.length; k++) {
        if (undetermined[outputs[k]] == 0) continue;
        for (final list in [
          moments.mean,
          ...moments.componentMeans,
          ...moments.slopes.nonNulls,
        ]) {
          list[k] = double.nan;
        }
        for (final list in [
          moments.variance,
          ...moments.componentVariances,
          ...moments.slopeVariances.nonNulls,
        ]) {
          list[k] = double.infinity;
        }
      }
    }
    return newFilteringResult(
      times: moments.times,
      mean: moments.mean,
      variance: moments.variance,
      trendIndex: _trendIndex(),
      measurementVariance: measurementVariance,
      componentMeans: moments.componentMeans,
      componentVariances: moments.componentVariances,
      componentSlopes: moments.slopes,
      componentSlopeVariances: moments.slopeVariances,
    );
  }

  /// Projects the signal past the last observation, at each time in
  /// [horizon].
  ///
  /// One forward pass and then a walk along the horizon, so `O(N + H)` time
  /// and no history kept. [horizon] must be sorted ascending and must not
  /// start before the last observation; for output *within* the data, ask
  /// [smooth] for a grid instead, which conditions on the whole series rather
  /// than only on the past.
  ///
  /// A horizon whose first entry *is* the last observation time reports the
  /// filtered state there: the estimate conditioned on everything up to and
  /// including that reading. That is the figure to show when it must not move
  /// once shown.
  ///
  /// [signal] names the components whose sum is projected, as for [smooth].
  ///
  /// Throws [UnderdeterminedModelException] when the data cannot determine the
  /// model's flat directions (see [initialization]), [ArgumentError] for
  /// unsorted or non-finite input, and for a [signal] that is empty or names a
  /// component the model does not have.
  ForecastResult forecast(
    List<Observation> observations,
    List<double> horizon, {
    Set<int>? signal,
  }) {
    _checkSignal(signal);
    if (observations.isEmpty) {
      throw ArgumentError('nothing to forecast from: no observations');
    }
    final last = observations.last.time;
    for (var i = 0; i < horizon.length; i++) {
      if (!horizon[i].isFinite) {
        throw ArgumentError.value(horizon[i], 'horizon[$i]', 'not finite');
      }
      if (i > 0 && horizon[i] < horizon[i - 1]) {
        throw ArgumentError(
          'horizon must be sorted ascending, but horizon[$i] '
          '(${horizon[i]}) precedes horizon[${i - 1}] (${horizon[i - 1]})',
        );
      }
      if (horizon[i] < last) {
        throw ArgumentError(
          'horizon[$i] (${horizon[i]}) is before the last '
          'observation at $last. Use smooth(observations, grid: ...) for '
          'times inside the data; it conditions on everything, not just on '
          'what came before.',
        );
      }
    }

    final timeline = Timeline.merge(observations, null);
    final filter = KalmanFilter(
      components,
      measurementVariance: measurementVariance,
      initialization: initialization,
      noiseScales: noiseScales,
    );
    final result = filter.run(timeline);
    final times = Float64List.fromList(horizon);
    final projected = filter.project(last, times, result, signal: signal);

    return newForecastResult(
      times: times,
      mean: projected.mean,
      variance: projected.variance,
      measurementVariance: measurementVariance,
    );
  }

  /// Throws [ArgumentError] unless [signal] is null or names at least one
  /// component, and only components the model has.
  void _checkSignal(Set<int>? signal) {
    if (signal == null) return;
    if (signal.isEmpty) {
      throw ArgumentError.value(signal, 'signal', 'names no component');
    }
    for (final index in signal) {
      if (index < 0 || index >= components.length) {
        throw ArgumentError.value(
          signal,
          'signal',
          'has no component $index; the model has ${components.length}',
        );
      }
    }
  }

  /// The steps [_moments] and [_coefficients] will read: the output grid, plus
  /// the last step, where the regression coefficients are taken from.
  ///
  /// Folding the flat directions into a step costs `O(stateDim^2 * d)`, so on
  /// a model with many regression columns it is worth doing only where the
  /// answer is wanted.
  static Int32List _stepsWorthFolding(Timeline timeline) {
    final outputs = timeline.outputIndices;
    final last = timeline.length - 1;
    if (last < 0) return outputs;
    if (outputs.isNotEmpty && outputs.last == last) return outputs;
    final wanted = Int32List(outputs.length + 1);
    wanted.setAll(0, outputs);
    wanted[outputs.length] = last;
    return wanted;
  }

  FilterResult _filter(Timeline timeline, {required bool keepHistory}) =>
      forwardPass(
        components,
        timeline,
        measurementVariance: measurementVariance,
        initialization: initialization,
        noiseScales: noiseScales,
        keepHistory: keepHistory,
      );

  /// Collapses the kept states down to the quantities callers actually plot:
  /// the signal, its variance, each component's share, and each component's
  /// rate where it has one.
  ///
  /// The signal is the sum over [included], or over every component when it
  /// is null.
  ({
    Float64List times,
    Float64List mean,
    Float64List variance,
    List<Float64List> componentMeans,
    List<Float64List> componentVariances,
    List<Float64List?> slopes,
    List<Float64List?> slopeVariances,
  })
  _moments(Timeline timeline, FilterResult filtered, Set<int>? included) {
    final n = stateDim;
    final indices = timeline.outputIndices;
    final count = indices.length;
    final mean = filtered.stateMean!;
    final covariance = filtered.stateCovariance!;

    final offsets = blockOffsets(components);

    final h = Float64List(n);
    final slices = [
      for (var b = 0; b < components.length; b++)
        Float64List.sublistView(
          h,
          offsets[b],
          offsets[b] + components[b].stateDim,
        ),
    ];
    // The signal's loadings: h itself, or h with the blocks left out of the
    // signal held at zero.
    final g = included == null ? h : Float64List(n);

    final times = Float64List(count);
    final signal = Float64List(count);
    final signalVariance = Float64List(count);
    final componentMeans = [
      for (var b = 0; b < components.length; b++) Float64List(count),
    ];
    final componentVariances = [
      for (var b = 0; b < components.length; b++) Float64List(count),
    ];
    final rates = [
      for (final component in components) component.rateStateIndex,
    ];
    final slopes = [
      for (final rate in rates) rate == null ? null : Float64List(count),
    ];
    final slopeVariances = [
      for (final rate in rates) rate == null ? null : Float64List(count),
    ];

    for (var k = 0; k < count; k++) {
      final t = indices[k];
      final row = t * n;
      final block = t * n * n;
      times[k] = timeline.times[t];
      for (var b = 0; b < components.length; b++) {
        components[b].observationAt(times[k], slices[b]);
      }
      if (included != null) {
        for (final b in included) {
          final start = offsets[b];
          g.setRange(start, start + components[b].stateDim, h, start);
        }
      }

      var total = 0.0;
      for (var i = 0; i < n; i++) {
        total += g[i] * mean[row + i];
      }
      signal[k] = total;

      var spread = 0.0;
      for (var i = 0; i < n; i++) {
        if (g[i] == 0) continue;
        var sum = 0.0;
        for (var j = 0; j < n; j++) {
          sum += covariance[block + i * n + j] * g[j];
        }
        spread += g[i] * sum;
      }
      signalVariance[k] = spread;

      for (var b = 0; b < components.length; b++) {
        final start = offsets[b];
        final dim = components[b].stateDim;
        var contribution = 0.0;
        var own = 0.0;
        for (var i = 0; i < dim; i++) {
          contribution += h[start + i] * mean[row + start + i];
          for (var j = 0; j < dim; j++) {
            own +=
                h[start + i] *
                covariance[block + (start + i) * n + start + j] *
                h[start + j];
          }
        }
        componentMeans[b][k] = contribution;
        componentVariances[b][k] = own;

        final rate = rates[b];
        if (rate != null) {
          final at = start + rate;
          slopes[b]![k] = mean[row + at];
          slopeVariances[b]![k] = covariance[block + at * n + at];
        }
      }
    }

    return (
      times: times,
      mean: signal,
      variance: signalVariance,
      componentMeans: componentMeans,
      componentVariances: componentVariances,
      slopes: slopes,
      slopeVariances: slopeVariances,
    );
  }

  /// Reads the regression coefficients off the smoothed states.
  ///
  /// They are taken at the last step rather than the last output time, because
  /// a caller may ask for an empty grid and there would then be no output to
  /// read. Otherwise it makes no difference: a state with `A = I` and `Q = 0`
  /// has the same smoothed posterior at every step.
  List<Coefficient> _coefficients(
    Timeline timeline,
    FilterResult filtered,
    List<int> offsets,
  ) {
    final found = <Coefficient>[];
    final n = stateDim;
    final last = timeline.length - 1;
    if (last < 0) return const [];
    final mean = filtered.stateMean!;
    final covariance = filtered.stateCovariance!;

    for (var b = 0; b < components.length; b++) {
      final component = components[b];
      if (component is! RegressionComponent) continue;
      for (var i = 0; i < component.regressors.length; i++) {
        final at = offsets[b] + i;
        found.add(
          newCoefficient(
            name: component.regressors[i].name,
            estimate: mean[last * n + at],
            variance: covariance[last * n * n + at * n + at],
          ),
        );
      }
    }
    return found;
  }

  /// The component [SmoothingResult.trendSlope] reads: the first
  /// non-stationary component with a rate state, or failing that the first
  /// with one at all.
  int? _trendIndex() {
    int? stationary;
    for (var b = 0; b < components.length; b++) {
      final component = components[b];
      if (component.rateStateIndex == null) continue;
      if (component.diffuseStates.contains(true)) return b;
      stationary ??= b;
    }
    return stationary;
  }

  @override
  bool operator ==(Object other) {
    if (other is! StructuralModel ||
        other.measurementVariance != measurementVariance ||
        other.initialization != initialization ||
        other.components.length != components.length ||
        other.noiseScales.length != noiseScales.length) {
      return false;
    }
    for (var i = 0; i < components.length; i++) {
      if (other.components[i] != components[i]) return false;
    }
    for (var i = 0; i < noiseScales.length; i++) {
      if (other.noiseScales[i] != noiseScales[i]) return false;
    }
    return true;
  }

  @override
  int get hashCode => Object.hash(
    measurementVariance,
    initialization,
    Object.hashAll(components),
    Object.hashAll(noiseScales),
  );

  @override
  String toString() => noiseScales.isEmpty
      ? 'StructuralModel($components, measurementVariance: '
            '$measurementVariance)'
      : 'StructuralModel($components, measurementVariance: '
            '$measurementVariance, noiseScales: $noiseScales)';
}
