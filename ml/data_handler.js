// ml/data_handler.js
// Handles fetching, parsing, and distributing real-time PPG/vital data
// Guys use this page to add datasets 

export class DataHandler {
  constructor(updateCallback) {
    // updateCallback is a function passed from the dashboard
    // that receives fresh data (e.g., heart rate, fatigue)
    this.updateCallback = updateCallback;

    // for now, we’ll simulate data every few seconds
    this.fakeDataLoop();
  }

  // ---- TODO: Replace this with actual Cloud API or WebSocket connection ----
  fakeDataLoop() {
    setInterval(() => {
      const heartRate = Math.floor(Math.random() * 40) + 60;  // 60–100 bpm
      const fatigue = Math.floor(Math.random() * 10);          // 0–10 scale
      const stable = heartRate < 95 && fatigue < 7 ? "Stable" : "Alert";

      // Send data to dashboard
      this.updateCallback({
        heartRate,
        fatigue,
        stable
      });
    }, 2000);
  }

  // Example structure for future live data streaming
  async fetchFromAPI(apiKey, url) {
    try {
      const response = await fetch(`${url}?api_key=${apiKey}`);
      const data = await response.json();
      this.updateCallback(data);
    } catch (err) {
      console.error("API fetch error:", err);
    }
  }

  // Example for connecting to a WebSocket (Caire or local server)
  connectToWebSocket(wsUrl) {
    const socket = new WebSocket(wsUrl);
    socket.onmessage = (event) => {
      const message = JSON.parse(event.data);
      this.updateCallback(message);
    };
    socket.onerror = (err) => console.error("WebSocket error:", err);
  }
}
