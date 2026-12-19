/** Test double for the browser EventSource, which jsdom does not provide. */
export class FakeEventSource {
  static instances: FakeEventSource[] = [];

  readyState = 0;
  closed = false;
  private listeners = new Map<string, Set<(event: Event) => void>>();

  constructor(public readonly url: string) {
    FakeEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: (event: Event) => void): void {
    const set = this.listeners.get(type) ?? new Set();
    set.add(listener);
    this.listeners.set(type, set);
  }

  removeEventListener(type: string, listener: (event: Event) => void): void {
    this.listeners.get(type)?.delete(listener);
  }

  close(): void {
    this.closed = true;
    this.readyState = 2;
  }

  /** Deliver a named server event, as the SSE stream would. */
  emit(type: string, id: number, data: unknown): void {
    const event = new MessageEvent(type, {
      data: JSON.stringify(data),
      lastEventId: String(id),
    });
    this.listeners.get(type)?.forEach((listener) => listener(event));
  }

  /** Deliver a native connection error (no data, not a job failure). */
  fail(): void {
    this.readyState = 0;
    const event = new Event("error");
    this.listeners.get("error")?.forEach((listener) => listener(event));
  }

  static reset(): void {
    FakeEventSource.instances = [];
  }
}
