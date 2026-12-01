// Posts one notification: notify "Title" "Message". Lives in an app bundle
// named and iconed like OTVision Traffic Analyzer so macOS shows that sender.
import Cocoa
import UserNotifications

let args = CommandLine.arguments
let title = args.count > 1 ? args[1] : "OTVision Traffic Analyzer"
let body = args.count > 2 ? args[2] : ""
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let center = UNUserNotificationCenter.current()
center.requestAuthorization(options: [.alert, .sound]) { _, _ in
    let content = UNMutableNotificationContent()
    content.title = title
    content.body = body
    content.sound = .default
    let request = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
    center.add(request) { _ in
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) { exit(0) }
    }
}
DispatchQueue.main.asyncAfter(deadline: .now() + 60) { exit(0) }
app.run()
