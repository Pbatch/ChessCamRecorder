// Packages the Kotlin bindings and the Android libraries that scripts/build-ffi.sh android writes into native/ as an
// AAR, net.chesscam:chesscam-core, which .github/workflows/publish-android.yml publishes to GitHub Packages.
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "chesscam-core"
