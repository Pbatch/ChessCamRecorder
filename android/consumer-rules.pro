# JNA finds the bindings' structures, callbacks and library interface by reflection, so R8 in the app must keep them
-keep class com.sun.jna.** { *; }
-keep class * implements com.sun.jna.** { *; }
-keep class net.chesscam.core.** { *; }
-dontwarn java.awt.**
