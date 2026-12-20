// Builds the AAR from what scripts/build-ffi.sh android writes into native/: run that first, then
//   gradle -p android assembleRelease          android/build/outputs/aar/chesscam-core-release.aar
//   gradle -p android publishToMavenLocal      to try it in an app from ~/.m2
//   gradle -p android publish                  to GitHub Packages, with GITHUB_ACTOR and GITHUB_TOKEN set (CI does)
import groovy.json.JsonSlurper

plugins {
    id("com.android.library") version "9.5.3"
    `maven-publish`
}

// The same version as the npm package, so one release tag (v<version>) names both
val packageJson = JsonSlurper().parse(file("../package.json")) as Map<*, *>
group = "net.chesscam"
version = packageJson["version"] as String

android {
    namespace = "net.chesscam.core"
    compileSdk = 36
    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")
    }
    sourceSets.named("main") {
        kotlin.directories.add("../native/kotlin")
        jniLibs.directories.add("../native/android/jniLibs")
    }
    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

dependencies {
    // The bindings call the Rust library through JNA, and their public types use it
    api("net.java.dev.jna:jna:5.17.0@aar")
}

publishing {
    publications {
        register<MavenPublication>("release") {
            artifactId = "chesscam-core"
            afterEvaluate { from(components["release"]) }
            pom {
                name = "ChessCam core"
                description = "ChessCam's recorder (the Rust core, through UniFFI) for Android apps"
                url = "https://github.com/Pbatch/ChessCamRecorder"
                licenses {
                    license {
                        name = "MIT"
                    }
                }
            }
        }
    }
    repositories {
        maven {
            name = "GitHubPackages"
            url = uri("https://maven.pkg.github.com/Pbatch/ChessCamRecorder")
            credentials {
                username = System.getenv("GITHUB_ACTOR")
                password = System.getenv("GITHUB_TOKEN")
            }
        }
    }
}
