/**
 * Book-keeping for revealed key values: one reveal request in flight per
 * credential, one hide timer per credential, and nothing scheduled after the
 * page is gone.
 */
export class RevealTimers {
  private timers = new Map<string, ReturnType<typeof setTimeout>>();
  private inFlight = new Set<string>();
  private active = true;

  /** Mark the page mounted (again, under React StrictMode). */
  activate(): void {
    this.active = true;
  }

  /** Cancel every timer and refuse further work until `activate`. */
  dispose(): void {
    this.active = false;
    this.timers.forEach((t) => clearTimeout(t));
    this.timers.clear();
    this.inFlight.clear();
  }

  isActive(): boolean {
    return this.active;
  }

  /** Start a reveal for `id`; false when one is already running. */
  begin(id: string): boolean {
    if (!this.active || this.inFlight.has(id)) return false;
    this.inFlight.add(id);
    return true;
  }

  end(id: string): void {
    this.inFlight.delete(id);
  }

  /** (Re)arm the hide timer for `id`, replacing any earlier one. */
  arm(id: string, ms: number, onExpire: () => void): void {
    this.cancel(id);
    if (!this.active) return;
    this.timers.set(
      id,
      setTimeout(() => {
        this.timers.delete(id);
        onExpire();
      }, ms),
    );
  }

  cancel(id: string): void {
    const t = this.timers.get(id);
    if (t !== undefined) clearTimeout(t);
    this.timers.delete(id);
  }
}
