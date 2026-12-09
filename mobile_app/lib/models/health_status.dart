enum HealthState { checking, available, unavailable, disabled }

class HealthStatus {
  const HealthStatus(this.state, this.message);

  final HealthState state;
  final String message;
}
